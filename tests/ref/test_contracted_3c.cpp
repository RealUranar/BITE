// Density-contracted three-index drivers (contract_3c_density / contract_3c_coefficients) against the
// explicit contraction of the tensors of the existing pair-list / dense drivers (Screening::off):
// water, benzene, decane, Fe(CO)5, water dimer 10 A apart; def2-SVP / def2-TZVP + def2-universal-jkfit;
// random symmetric and core-Hamiltonian densities; Coulomb (1/r, erf, erfc) and overlap metric.
// Criteria: unscreened <= 1e-11 relative to max|result|; default screening (1e-14) <= 1e-12 relative to
// the unscreened contraction; looser thresholds 1e-12 / 1e-9 within the documented per-block bound;
// several densities at once == one at a time (bit-identical); thread-count independence (bit-identical).
#include <doctest.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "common/portable_random.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

ExecOptions exact(double omega = 0.0) {
  ExecOptions o;
  o.omega = omega;
  o.screening = Screening::off();
  return o;
}

ExecOptions screened(double tau, double omega = 0.0, int nt = 0) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nt;
  o.screening.threshold = tau;
  return o;
}

struct Case {
  std::string label;
  std::vector<Atom> atoms;
  std::string orb;
};

/// gamma and J for two densities / two coefficient vectors vs the reference; screening errors.
void run_case(const Case& cs, FitMetric metric, double omega, bool thresholds) {
  const Basis orb = load_basis(cs.atoms, cs.orb), aux = load_basis(cs.atoms, "def2-universal-jkfit");
  const std::size_t n = orb.nbf(), m = aux.nbf();
  Vec D = random_density(orb, 7);
  const Vec Dc = core_density(orb, cs.atoms);
  D.insert(D.end(), Dc.begin(), Dc.end());
  Vec c(2 * m);
  {
    std::mt19937_64 rng(3);
    bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
    for (double& x : c) x = u(rng);
  }
  // realistic coefficients: gamma of the core density scaled (same magnitude as fitted ones)
  const Ref3c ref = reference_3c(orb, aux, metric, 2, D.data(), 2, c.data(), exact(omega));
  const std::string tag = cs.label + (metric == FitMetric::Coulomb ? " coulomb" : " overlap") + " omega=" + std::to_string(omega);
  const Vec g0 = contract_3c_density(orb, aux, metric, D, exact(omega));
  const Vec J0 = contract_3c_coefficients(orb, aux, metric, c, exact(omega));
  for (int d = 0; d < 2; ++d) {
    const std::span<const double> gs(g0.data() + d * m, m), gr(ref.gamma.data() + d * m, m);
    const std::span<const double> js(J0.data() + d * n * n, n * n), jr(ref.J.data() + d * n * n, n * n);
    INFO(tag << " d=" << d << " gamma err " << rel_err(gs, gr) << " J err " << rel_err(js, jr));
    CHECK(rel_err(gs, gr) <= 1e-11);
    CHECK(rel_err(js, jr) <= 1e-11);
  }
  // default screening vs unscreened
  const Vec Jd = contract_3c_coefficients(orb, aux, metric, c, [&] {
    ExecOptions o;
    o.omega = omega;
    return o;
  }());
  {
    ExecOptions o;
    o.omega = omega;
    const Vec gdo = contract_3c_density(orb, aux, metric, D, o);
    const double eg = rel_err(gdo, g0), ej = rel_err(Jd, J0);
    MESSAGE(tag << ": default screening rel. error gamma " << eg << ", J " << ej);
    CHECK(eg <= 1e-12);
    CHECK(ej <= 1e-12);
  }
  if (thresholds)
    for (double tau : {1e-12, 1e-9}) {
      const Vec gt = contract_3c_density(orb, aux, metric, D, screened(tau, omega));
      const Vec Jt = contract_3c_coefficients(orb, aux, metric, c, screened(tau, omega));
      double eg = 0.0, ej = 0.0;
      for (std::size_t i = 0; i < gt.size(); ++i) eg = std::max(eg, std::fabs(gt[i] - g0[i]));
      for (std::size_t i = 0; i < Jt.size(); ++i) ej = std::max(ej, std::fabs(Jt[i] - J0[i]));
      MESSAGE(tag << ": tau=" << tau << " max abs error gamma " << eg << " (max " << max_abs(g0) << "), J " << ej
                  << " (max " << max_abs(J0) << ")");
      // documented per-block bound nfunc * tau * max(1, w) summed over blocks; in practice << tau * 100
      CHECK(eg <= 100 * tau);
      CHECK(ej <= 100 * tau);
    }
}

}  // namespace

TEST_CASE("contract_3c: water def2-SVP / def2-TZVP, all operators and metrics") {
  for (const char* b : {"def2-svp", "def2-tzvp"}) {
    const Case cs{std::string("water/") + b, water(), b};
    run_case(cs, FitMetric::Coulomb, 0.0, true);
    run_case(cs, FitMetric::Coulomb, 0.3, false);
    run_case(cs, FitMetric::Coulomb, -0.3, false);
    run_case(cs, FitMetric::Overlap, 0.0, true);
  }
}

TEST_CASE("contract_3c: benzene def2-SVP / def2-TZVP") {
  run_case({"benzene/def2-svp", benzene(), "def2-svp"}, FitMetric::Coulomb, 0.0, true);
  run_case({"benzene/def2-svp", benzene(), "def2-svp"}, FitMetric::Overlap, 0.0, true);
  run_case({"benzene/def2-tzvp", benzene(), "def2-tzvp"}, FitMetric::Coulomb, 0.0, false);
  run_case({"benzene/def2-svp", benzene(), "def2-svp"}, FitMetric::Coulomb, -0.3, false);
}

TEST_CASE("contract_3c: decane, Fe(CO)5, water dimer far apart (def2-SVP)") {
  run_case({"decane/def2-svp", decane(), "def2-svp"}, FitMetric::Coulomb, 0.0, true);
  run_case({"decane/def2-svp", decane(), "def2-svp"}, FitMetric::Overlap, 0.0, false);
  run_case({"fe(co)5/def2-svp", fe_co5(), "def2-svp"}, FitMetric::Coulomb, 0.0, true);
  run_case({"fe(co)5/def2-svp", fe_co5(), "def2-svp"}, FitMetric::Overlap, 0.0, false);
  run_case({"water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp"}, FitMetric::Coulomb, 0.0, true);
  run_case({"water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp"}, FitMetric::Overlap, 0.0, true);
}

TEST_CASE("contract_3c: cartesian basis, dense driver reference") {
  const auto at = water();
  const Basis orb = load_basis(at, "def2-svp", Angular::Cartesian), aux = load_basis(at, "def2-universal-jkfit", Angular::Cartesian);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const Vec D = random_density(orb, 5);
  Vec c(m);
  for (std::size_t P = 0; P < m; ++P) c[P] = std::sin(0.37 * static_cast<double>(P));
  for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap}) {
    const Vec T = met == FitMetric::Coulomb ? coulomb_3c(orb, aux, exact()) : overlap_3c(orb, aux, exact());
    Vec g(m, 0.0), J(n * n, 0.0);
    for (std::size_t ab = 0; ab < n * n; ++ab)
      for (std::size_t P = 0; P < m; ++P) {
        g[P] += D[ab] * T[ab * m + P];
        J[ab] += c[P] * T[ab * m + P];
      }
    CHECK(rel_err(contract_3c_density(orb, aux, met, D, exact()), g) <= 1e-11);
    CHECK(rel_err(contract_3c_coefficients(orb, aux, met, c, exact()), J) <= 1e-11);
  }
}

TEST_CASE("contract_3c: several densities at once == one at a time; non-symmetric D; threads") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp"), aux = load_basis(at, "def2-universal-jkfit");
  const std::size_t n = orb.nbf(), m = aux.nbf();
  Vec D3;
  for (int s = 0; s < 3; ++s) {
    const Vec d = random_density(orb, 100 + static_cast<std::uint64_t>(s));
    D3.insert(D3.end(), d.begin(), d.end());
  }
  Vec c3(3 * m);
  for (std::size_t i = 0; i < c3.size(); ++i) c3[i] = std::cos(0.11 * static_cast<double>(i));
  for (FitMetric met : {FitMetric::Coulomb, FitMetric::Overlap}) {
    const Vec g3 = contract_3c_density(orb, aux, met, D3);
    const Vec J3 = contract_3c_coefficients(orb, aux, met, c3);
    // one at a time: the screening weight differs (max over all densities), so compare to 1e-13 and
    // bit-identically with screening off
    for (int s = 0; s < 3; ++s) {
      const std::span<const double> Ds(D3.data() + s * n * n, n * n), cs(c3.data() + s * m, m);
      const Vec g1 = contract_3c_density(orb, aux, met, Ds);
      const Vec J1 = contract_3c_coefficients(orb, aux, met, cs);
      CHECK(rel_err(std::span<const double>(g3.data() + s * m, m), g1) <= 1e-13);
      CHECK(rel_err(std::span<const double>(J3.data() + s * n * n, n * n), J1) <= 1e-13);
    }
    const Vec g3x = contract_3c_density(orb, aux, met, D3, exact());
    const Vec g1x = contract_3c_density(orb, aux, met, std::span<const double>(D3.data() + n * n, n * n), exact());
    CHECK(bit_equal(std::span<const double>(g3x.data() + m, m), g1x));
    // non-symmetric D gives exactly the result of its symmetric part
    const Vec Dn = random_density(orb, 9, false);
    Vec Dsym(n * n);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) Dsym[a * n + b] = 0.5 * (Dn[a * n + b] + Dn[b * n + a]);
    CHECK(rel_err(contract_3c_density(orb, aux, met, Dn, exact()), contract_3c_density(orb, aux, met, Dsym, exact())) <=
          1e-14);
    // J exactly symmetric
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < a; ++b) REQUIRE(J3[a * n + b] == J3[b * n + a]);
    // thread-count independence (bit-identical)
    for (int nt : {1, 3, 8, 32}) {
      const Vec gt = contract_3c_density(orb, aux, met, D3, screened(1e-14, 0.0, nt));
      const Vec Jt = contract_3c_coefficients(orb, aux, met, c3, screened(1e-14, 0.0, nt));
      INFO("nthreads " << nt);
      CHECK(bit_equal(gt, g3));
      CHECK(bit_equal(Jt, J3));
    }
  }
}
