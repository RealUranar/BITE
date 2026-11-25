// Integral-direct J / K (build_jk) against the contraction of the dense (mu nu|la si) tensor of
// coulomb_4c (Screening::off) on small systems (water def2-SVP / def2-TZVP, ammonia, water dimer 10 A
// apart; 1/r, erf, erfc), random and core-Hamiltonian densities; screening on/off errors (1e-14 default,
// 1e-12, 1e-9); several densities at once; J-only / K-only; non-symmetric D; thread-count independence
// (bit-identical); J against RI-J (benzene def2-SVP + jkfit) within the fitting error.
#include <doctest.h>

#include <cmath>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "gtoint/gtoint.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

ExecOptions opts(double tau, double omega = 0.0, int nt = 0) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nt;
  if (tau > 0)
    o.screening.threshold = tau;
  else
    o.screening = Screening::off();
  return o;
}

void run(const std::string& label, const std::vector<Atom>& atoms, const char* bas, double omega, bool thresholds) {
  const Basis orb = load_basis(atoms, bas);
  const std::size_t n = orb.nbf(), n2 = n * n;
  Vec D = random_density(orb, 21);
  const Vec Dc = core_density(orb, atoms);
  D.insert(D.end(), Dc.begin(), Dc.end());
  Vec Jr, Kr;
  reference_jk(orb, 2, D.data(), Jr, Kr, omega);
  const std::string tag = label + " omega=" + std::to_string(omega);
  const JKResult x = build_jk(orb, D, true, true, opts(0.0, omega));
  for (int d = 0; d < 2; ++d) {
    const std::span<const double> j(x.J.data() + d * n2, n2), jr(Jr.data() + d * n2, n2);
    const std::span<const double> k(x.K.data() + d * n2, n2), kr(Kr.data() + d * n2, n2);
    INFO(tag << " d=" << d << " J err " << rel_err(j, jr) << " K err " << rel_err(k, kr));
    CHECK(rel_err(j, jr) <= 1e-11);
    CHECK(rel_err(k, kr) <= 1e-11);
  }
  const JKResult s = build_jk(orb, D, true, true, opts(1e-14, omega));
  MESSAGE(tag << ": default screening rel. error J " << rel_err(s.J, x.J) << ", K " << rel_err(s.K, x.K));
  CHECK(rel_err(s.J, x.J) <= 1e-12);
  CHECK(rel_err(s.K, x.K) <= 1e-12);
  if (thresholds)
    for (double tau : {1e-12, 1e-9}) {
      const JKResult t = build_jk(orb, D, true, true, opts(tau, omega));
      double ej = 0.0, ek = 0.0;
      for (std::size_t i = 0; i < t.J.size(); ++i) {
        ej = std::max(ej, std::fabs(t.J[i] - x.J[i]));
        ek = std::max(ek, std::fabs(t.K[i] - x.K[i]));
      }
      MESSAGE(tag << ": tau=" << tau << " max abs error J " << ej << " (max " << max_abs(x.J) << "), K " << ek
                  << " (max " << max_abs(x.K) << ")");
      CHECK(ej <= 100 * tau);
      CHECK(ek <= 100 * tau);
    }
  // J only / K only give the same matrices (with screening off: bit-identical)
  const JKResult jo = build_jk(orb, D, true, false, opts(0.0, omega));
  const JKResult ko = build_jk(orb, D, false, true, opts(0.0, omega));
  CHECK(jo.K.empty());
  CHECK(ko.J.empty());
  CHECK(bit_equal(jo.J, x.J));
  CHECK(bit_equal(ko.K, x.K));
}

}  // namespace

TEST_CASE("build_jk vs dense (ab|cd): water, ammonia, water dimer") {
  run("water/def2-svp", water(), "def2-svp", 0.0, true);
  run("water/def2-svp", water(), "def2-svp", 0.3, false);
  run("water/def2-svp", water(), "def2-svp", -0.3, false);
  run("water/def2-tzvp", water(), "def2-tzvp", 0.0, false);
  run("ammonia/def2-svp", ammonia(), "def2-svp", 0.0, false);
  run("water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp", 0.0, true);
  run("water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp", -0.3, true);
}

TEST_CASE("build_jk: several densities, non-symmetric D, exact symmetry, threads") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n;
  Vec D3;
  for (int s = 0; s < 2; ++s) {
    const Vec d = random_density(orb, 300 + static_cast<std::uint64_t>(s));
    D3.insert(D3.end(), d.begin(), d.end());
  }
  const Vec Dc = core_density(orb, at);
  D3.insert(D3.end(), Dc.begin(), Dc.end());
  const JKResult all = build_jk(orb, D3);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < a; ++b) {
      REQUIRE(all.J[a * n + b] == all.J[b * n + a]);
      REQUIRE(all.K[a * n + b] == all.K[b * n + a]);
    }
  for (int s = 0; s < 3; ++s) {
    const JKResult one = build_jk(orb, std::span<const double>(D3.data() + s * n2, n2));
    // screening weights are maxima over all densities: equal to 1e-13 (bit-identical with screening off)
    CHECK(rel_err(std::span<const double>(all.J.data() + s * n2, n2), one.J) <= 1e-13);
    CHECK(rel_err(std::span<const double>(all.K.data() + s * n2, n2), one.K) <= 1e-13);
  }
  {
    const JKResult a0 = build_jk(orb, std::span<const double>(D3.data(), 2 * n2), true, true, opts(0.0));
    const JKResult b0 = build_jk(orb, std::span<const double>(D3.data() + n2, n2), true, true, opts(0.0));
    CHECK(bit_equal(std::span<const double>(a0.J.data() + n2, n2), b0.J));
    CHECK(bit_equal(std::span<const double>(a0.K.data() + n2, n2), b0.K));
  }
  const Vec Dn = random_density(orb, 77, false);
  Vec Dsym(n2);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b) Dsym[a * n + b] = 0.5 * (Dn[a * n + b] + Dn[b * n + a]);
  const JKResult xn = build_jk(orb, Dn), xs = build_jk(orb, Dsym);
  CHECK(rel_err(xn.J, xs.J) <= 1e-14);
  CHECK(rel_err(xn.K, xs.K) <= 1e-14);
  for (int nt : {1, 5, 16, 32}) {
    const JKResult t = build_jk(orb, D3, true, true, opts(1e-14, 0.0, nt));
    INFO("nthreads " << nt);
    CHECK(bit_equal(t.J, all.J));
    CHECK(bit_equal(t.K, all.K));
  }
}

TEST_CASE("build_jk: J against RI-J (benzene def2-SVP + def2-universal-jkfit)") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp"), aux = load_basis(at, "def2-universal-jkfit");
  const std::size_t n = orb.nbf();
  const Vec D = core_density(orb, at);
  const JKResult x = build_jk(orb, D, true, false);
  const Vec Jri = coulomb_matrix_ri(orb, aux, D);
  const double e = rel_err(Jri, x.J);
  const double E = 0.5 * trace_product(D.data(), x.J.data(), n * n), Eri = 0.5 * trace_product(D.data(), Jri.data(), n * n);
  MESSAGE("RI-J vs direct J: max rel. error " << e << "; Coulomb energy " << E << " vs RI " << Eri << " (diff " << E - Eri
                                              << ")");
  CHECK(e <= 1e-3);
  CHECK(e >= 1e-9);  // a genuine fit, not an identity
  // Coulomb-metric RI underestimates the Coulomb energy (variational) by a small relative amount
  CHECK(Eri <= E);
  CHECK((E - Eri) / E <= 1e-4);
}
