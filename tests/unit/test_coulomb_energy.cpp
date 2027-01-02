// coulomb_energy against the energy from the J matrix, (mn|P) and (P|Q)
#include <doctest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"

using namespace bite;
using namespace bite::testing;

TEST_CASE("coulomb_energy: against build_jk, contract_3c_density and coulomb_2c") {
  const Basis b = load_basis(water(), "def2-tzvp"), x = load_basis(water(), "def2-universal-jkfit");
  const std::size_t n = b.nbf(), m = x.nbf();
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> D(n * n), c(m), J(n * n), g(m), M(m * m);
  for (double& v : D) v = u(rng);  // not symmetric: its symmetric part counts
  for (double& v : c) v = u(rng);
  for (double omega : {0.0, 0.4, -0.4}) {
    ExecOptions o;
    o.omega = omega;
    o.screening = Screening::off();
    build_jk(b, 1, D.data(), J.data(), nullptr, o);
    contract_3c_density(b, x, FitMetric::Coulomb, 1, D.data(), g.data(), o);
    coulomb_2c(x, M.data(), o);
    double orb = 0.0, both = 0.0;
    for (std::size_t i = 0; i < n * n; ++i) orb += 0.5 * D[i] * J[i];
    both = orb;
    for (std::size_t p = 0; p < m; ++p) {
      both -= c[p] * g[p];
      for (std::size_t q = 0; q < m; ++q) both += 0.5 * c[p] * M[p * m + q] * c[q];
    }
    const double scale = 1e-12 * std::fabs(orb);
    CHECK(std::fabs(coulomb_energy(b, D.data(), nullptr, nullptr, o) - orb) < scale);
    CHECK(std::fabs(coulomb_energy(b, D.data(), &x, c.data(), o) - both) < 1e-12 * (std::fabs(orb) + std::fabs(both)));
    o.screening.enabled = true;
    for (double thr : {1e-12, 1e-9}) {
      o.screening.threshold = thr;
      const double e = coulomb_energy(b, D.data(), &x, c.data(), o);
      MESSAGE("omega " << omega << ", threshold " << thr << ": " << e - both << " of " << both);
      CHECK(std::fabs(e - both) < 3e3 * thr + scale);
    }
    o.nthreads = 1;
    const double one = coulomb_energy(b, D.data(), &x, c.data(), o);
    o.nthreads = 3;
    CHECK(coulomb_energy(b, D.data(), &x, c.data(), o) == one);
  }
}

TEST_CASE("coulomb_energy: a NaN in the density reaches the result, null coefficients are refused") {
  const Basis b = load_basis(water(), "def2-svp");
  const std::size_t n = b.nbf();
  std::vector<double> D(n * n, 0.0);
  CHECK(coulomb_energy(b, D.data(), nullptr, nullptr) == 0.0);
  CHECK_THROWS_AS(coulomb_energy(b, D.data(), &b, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_energy(b, D.data(), nullptr, D.data()), std::invalid_argument);
  D[n + 2] = std::numeric_limits<double>::quiet_NaN();
  CHECK(std::isnan(coulomb_energy(b, D.data(), nullptr, nullptr)));
}
