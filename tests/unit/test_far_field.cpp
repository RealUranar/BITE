// ExecOptions::far_field (drivers/far_field.hpp): gamma and J of a long chain of random shells against the same calls
// without it. Contracted and tight shells between the atoms, auxiliary l = 0..6 (5 and more: always near), several densities.
#include <doctest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "bite/density_fitting.hpp"
#include "common/random_shells.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

struct Chain {
  Basis orb, aux;
};

Chain chain(Angular ang, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<Shell> b, x;
  for (int a = 0; a < 24; ++a) {
    const auto put = [&](std::vector<Shell>& v, ShellSpec s) {
      v.push_back(random_shell(rng, s, 0.5));
      if (v.back().center[0] += 4.0 * a; !x.empty() && x.back().atom == a) v.back().center = x.back().center;
      v.back().atom = a;
    };
    for (int l = 0; l <= 6; ++l) put(x, {l, l % 2 ? 1 : 3, 1});
    for (const ShellSpec s : {ShellSpec{0, 4, 1}, ShellSpec{1, 3, 2}, ShellSpec{2, 1, 1}}) put(b, s);
  }
  return {Basis(std::move(b), ang), Basis(std::move(x), ang)};
}

double largest(const std::vector<double>& a, const std::vector<double>* b = nullptr) {
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (const double d = std::fabs(a[i] - (b ? (*b)[i] : 0.0)); !(d <= m)) m = d;
  return m;
}

}  // namespace

TEST_CASE("far field of the fitted Coulomb matrix against every integral") {
  const Chain c = chain(Angular::Spherical, 7);
  const std::size_t n = c.orb.nbf(), m = c.aux.nbf(), nd = 2;
  std::mt19937_64 rng(11);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> D(nd * n * n), x(nd * m);
  for (double& v : D) v = u(rng);
  for (double& v : x) v = u(rng);
  ExecOptions o;
  const auto g0 = contract_3c_density(c.orb, c.aux, FitMetric::Coulomb, D, o);
  const auto j0 = contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, o);
  for (double eps : {1e-6, 1e-10}) {
    o.far_field = eps, o.nthreads = 1;
    const auto g = contract_3c_density(c.orb, c.aux, FitMetric::Coulomb, D, o);
    const auto j = contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, o);
    MESSAGE("eps " << eps << ": gamma " << largest(g, &g0) / largest(g0) << ", J " << largest(j, &j0) / largest(j0));
    CHECK(g != g0);
    CHECK(j != j0);
    CHECK(largest(g, &g0) <= 10 * eps * largest(g0));
    CHECK(largest(j, &j0) <= 10 * eps * largest(j0));
    // one bilinear form: sum gamma x = sum D J
    for (std::size_t d = 0; d < nd; ++d) {
      double a = 0, b = 0;
      for (std::size_t p = 0; p < m; ++p) a += g[d * m + p] * x[d * m + p];
      for (std::size_t p = 0; p < n * n; ++p) b += D[d * n * n + p] * j[d * n * n + p];
      CHECK(a == doctest::Approx(b).epsilon(1e-12));
    }
    o.nthreads = 4;
    CHECK(contract_3c_density(c.orb, c.aux, FitMetric::Coulomb, D, o) == g);
    CHECK(contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, o) == j);
  }
}

TEST_CASE("far field: 1 or more and NaN throw, tiny values end and count as 1e-16, negative ones are off") {
  const Chain c = chain(Angular::Spherical, 7);
  const std::vector<double> D(c.orb.nbf() * c.orb.nbf(), 1.0), x(c.aux.nbf(), 1.0);
  const auto gamma = [&](double eps, FitMetric metric = FitMetric::Coulomb) {
    ExecOptions o;
    o.far_field = eps;
    return contract_3c_density(c.orb, c.aux, metric, D, o);
  };
  for (double bad : {1.0, 1e3, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    ExecOptions o;
    o.far_field = bad;
    CHECK_THROWS_AS(gamma(bad), std::invalid_argument);
    CHECK_THROWS_AS(contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, o), std::invalid_argument);
    CHECK_NOTHROW(gamma(bad, FitMetric::Overlap));  // not used there
  }
  CHECK(gamma(1e-300) == gamma(1e-16));
  CHECK(gamma(-1.0) == gamma(0.0));
}

TEST_CASE("far field: without effect for a range-separated operator, Cartesian shells and small molecules") {
  for (int k = 0; k < 2; ++k) {
    const Chain c = chain(k ? Angular::Cartesian : Angular::Spherical, 7);
    const std::vector<double> D(c.orb.nbf() * c.orb.nbf(), 1.0), x(c.aux.nbf(), 1.0);
    ExecOptions o, f;
    o.omega = f.omega = k ? 0.0 : 0.3, f.far_field = 1e-8;
    CHECK(contract_3c_density(c.orb, c.aux, FitMetric::Coulomb, D, o) == contract_3c_density(c.orb, c.aux, FitMetric::Coulomb, D, f));
    CHECK(contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, o) == contract_3c_coefficients(c.orb, c.aux, FitMetric::Coulomb, x, f));
  }
}
