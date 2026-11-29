// coulomb_4c_gradient (density-contracted four-centre J/K nuclear gradient), no libcint:
//  * vs the contraction of the dense ip1 tensor coulomb_4c_deriv (total atom derivative assembled from the ip1
//    form by permutational symmetry), random generally contracted bases with several shells per atom, l <= 3,
//    spherical and cartesian, J-only / K-only / mixed / two terms with Da != Db, omega 0, 0.4, -0.4;
//  * vs central finite differences of E = sum_t cj Tr(Da J[Db]) + ck Tr(Da K[Db]) from build_jk, densities fixed;
//  * sum over atoms = 0; screening default vs off; 1 vs 4 threads bit-identical; argument checks.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace bite::drv {  // the previous implementation (src/drivers/jk_gradient.cpp), for the new-vs-old check
void coulomb_4c_gradient_v0(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                            const double* ck, int natom, double* out, const ExecOptions& opt);
}  // namespace bite::drv

namespace {

using Pos = std::array<double, 3>;
const std::vector<Pos> kAtoms = {{0.0, 0.0, 0.0}, {1.9, 0.4, -0.3}, {-0.6, 1.7, 0.9}};

// several shells per atom (generally contracted, l <= 3), centred on the atoms
struct Spec {
  int atom;
  ShellSpec s;
};
const std::vector<Spec> kSpecs = {{0, {0, 3, 2}}, {0, {1, 2, 1}}, {0, {2, 2, 1}}, {1, {0, 2, 1}},
                                  {1, {3, 1, 1}}, {1, {1, 3, 2}}, {2, {0, 1, 1}}, {2, {2, 2, 2}}};

Basis make_random(const std::vector<Pos>& at, Angular ang, unsigned seed = 11) {
  std::mt19937_64 rng(seed);
  std::vector<Shell> sh;
  for (const Spec& sp : kSpecs) {
    Shell s = random_shell(rng, sp.s.l, sp.s.nprim, sp.s.ncontr);
    s.center = at[static_cast<std::size_t>(sp.atom)];
    s.atom = sp.atom;
    sh.push_back(std::move(s));
  }
  return Basis(std::move(sh), ang);
}

std::vector<int> bf_atoms(const Basis& b) {
  std::vector<int> a(b.nbf());
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) a[v.offset + static_cast<std::size_t>(f)] = v.atom;
  }
  return a;
}

struct Terms {
  std::size_t nterm;
  Vec Da, Db, cj, ck;
};

// reference: contraction of the dense ip1 tensor T[x][m][n][l][s] = d(mn|ls)/d(centre of m)
Vec dense_reference(const Basis& b, const Terms& t, int natom, double omega) {
  ExecOptions o;
  o.omega = omega;
  o.screening = Screening::off();
  const Vec T = coulomb_4c_deriv(b, o);
  const std::size_t n = b.nbf(), n2 = n * n, n4 = n2 * n2;
  const std::vector<int> at = bf_atoms(b);
  Vec g(3 * static_cast<std::size_t>(natom), 0.0);
  for (std::size_t m = 0; m < n; ++m)
    for (std::size_t nn = 0; nn < n; ++nn)
      for (std::size_t l = 0; l < n; ++l)
        for (std::size_t s = 0; s < n; ++s) {
          double w = 0.0;
          for (std::size_t k = 0; k < t.nterm; ++k) {
            const double* A = t.Da.data() + k * n2;
            const double* B = t.Db.data() + k * n2;
            if (!t.cj.empty()) w += t.cj[k] * A[m * n + nn] * B[l * n + s];
            if (!t.ck.empty()) w += t.ck[k] * A[m * n + l] * B[nn * n + s];
          }
          if (w == 0.0) continue;
          for (std::size_t x = 0; x < 3; ++x) {
            const double* Tx = T.data() + x * n4;
            g[3 * static_cast<std::size_t>(at[m]) + x] += w * Tx[((m * n + nn) * n + l) * n + s];
            g[3 * static_cast<std::size_t>(at[nn]) + x] += w * Tx[((nn * n + m) * n + l) * n + s];
            g[3 * static_cast<std::size_t>(at[l]) + x] += w * Tx[((l * n + s) * n + m) * n + nn];
            g[3 * static_cast<std::size_t>(at[s]) + x] += w * Tx[((s * n + l) * n + m) * n + nn];
          }
        }
  return g;
}

Vec grad(const Basis& b, const Terms& t, const ExecOptions& o = {}) {
  return coulomb_4c_gradient(b, t.Da, t.Db, t.cj, t.ck, o);
}

double maxdiff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void check_sum_zero(const std::string& label, const Vec& g) {
  double s[3] = {0, 0, 0};
  for (std::size_t a = 0; a < g.size() / 3; ++a)
    for (int x = 0; x < 3; ++x) s[x] += g[3 * a + static_cast<std::size_t>(x)];
  const double m = std::max({std::fabs(s[0]), std::fabs(s[1]), std::fabs(s[2])});
  INFO(label << ": |sum_A g_A| = " << m << ", scale " << max_abs(g));
  CHECK(m <= 1e-11 * max_abs(g));
}

std::vector<Terms> term_sets(const Basis& b) {
  const Vec D1 = random_density(b, 1), D2 = random_density(b, 2), D3 = random_density(b, 3);
  Vec two_a(D1), two_b(D2);
  two_a.insert(two_a.end(), D3.begin(), D3.end());
  two_b.insert(two_b.end(), D1.begin(), D1.end());
  return {
      {1, D1, D1, {0.7}, {}},                    // J only
      {1, D1, D2, {}, {-0.3}},                   // K only, Da != Db
      {1, D1, D1, {0.5}, {-0.25}},               // RHF-like mixed
      {2, two_a, two_b, {0.5, -0.8}, {-0.4, 0.3}}  // two terms, Da != Db
  };
}

}  // namespace

TEST_CASE("coulomb_4c_gradient vs contraction of the dense coulomb_4c_deriv tensor") {
  const int natom = static_cast<int>(kAtoms.size());
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const double omega : {0.0, 0.4, -0.4}) {
      const Basis b = make_random(kAtoms, ang);
      const auto sets = term_sets(b);
      for (std::size_t k = 0; k < sets.size(); ++k) {
        if (omega != 0.0 && k != 3) continue;  // omega: the two-term mixed set only
        ExecOptions o;
        o.omega = omega;
        const Vec ref = dense_reference(b, sets[k], natom, omega);
        const std::string label = std::string(ang == Angular::Spherical ? "sph" : "cart") + " omega " +
                                  std::to_string(omega) + " set " + std::to_string(k);
        for (const bool off : {false, true}) {
          ExecOptions oo = o;
          if (off) oo.screening = Screening::off();
          const Vec g = grad(b, sets[k], oo);
          const double d = maxdiff(g, ref), S = max_abs(ref);
          const std::string mode = off ? " screening off" : " default screening";
          INFO(label << mode << ": max|d| = " << d << ", scale " << S);
          CHECK(d <= 1e-11 * S);
          check_sum_zero(label, g);
        }
      }
    }
}

TEST_CASE("coulomb_4c_gradient vs finite differences of build_jk energies (densities fixed)") {
  const Basis b0 = make_random(kAtoms, Angular::Spherical);
  const Terms t = term_sets(b0)[3];
  const std::size_t n2 = b0.nbf() * b0.nbf();
  ExecOptions o;
  o.screening = Screening::off();
  const Vec g = grad(b0, t, o);
  auto energy = [&](const std::vector<Pos>& at) {
    const Basis b = make_random(at, Angular::Spherical);
    double e = 0.0;
    for (std::size_t k = 0; k < t.nterm; ++k) {
      const JKResult jk = build_jk(b, std::span<const double>(t.Db.data() + k * n2, n2), true, true, o);
      e += t.cj[k] * trace_product(t.Da.data() + k * n2, jk.J.data(), n2) +
           t.ck[k] * trace_product(t.Da.data() + k * n2, jk.K.data(), n2);
    }
    return e;
  };
  const double h = 1e-3;
  double worst = 0.0;
  for (std::size_t a = 0; a < kAtoms.size(); ++a)
    for (std::size_t x = 0; x < 3; ++x) {
      const double st[4] = {-2 * h, -h, h, 2 * h};
      double f[4];
      for (int s = 0; s < 4; ++s) {
        auto at = kAtoms;
        at[a][x] += st[s];
        f[s] = energy(at);
      }
      const double fd = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h);
      worst = std::max(worst, std::fabs(fd - g[3 * a + x]));
    }
  INFO("FD: max|d| = " << worst << ", scale " << max_abs(g));
  CHECK(worst <= 1e-8 * max_abs(g));
}

TEST_CASE("coulomb_4c_gradient vs the previous implementation drv::coulomb_4c_gradient_v0; 1, 2, 3, 8 threads") {
  auto old = [](const Basis& b, const Terms& t, int natom, const ExecOptions& o) {
    Vec g(3 * static_cast<std::size_t>(natom));
    drv::coulomb_4c_gradient_v0(b, t.nterm, t.Da.data(), t.Db.data(), t.cj.empty() ? nullptr : t.cj.data(),
                                t.ck.empty() ? nullptr : t.ck.data(), natom, g.data(), o);
    return g;
  };
  double worst = 0.0;
  auto compare = [&](const std::string& label, const Basis& b, const Terms& t, int natom, ExecOptions o) {
    const Vec g = grad(b, t, o), g0 = old(b, t, natom, o);
    const double d = maxdiff(g, g0), S = max_abs(g0);
    worst = std::max(worst, d / S);
    INFO(label << ": new vs old max|d| = " << d << ", scale " << S);
    CHECK(d <= 1e-11 * S);
    for (const int nt : {2, 3, 8}) {
      ExecOptions on = o;
      on.nthreads = nt;
      CHECK(bit_equal(grad(b, t, on), g));
    }
  };
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_random(kAtoms, ang);
    const auto sets = term_sets(b);
    for (std::size_t k = 0; k < sets.size(); ++k)
      for (const double omega : {0.0, -0.4}) {
        ExecOptions o;
        o.nthreads = 1;
        o.omega = omega;
        compare("random set " + std::to_string(k) + " omega " + std::to_string(omega), b, sets[k],
                static_cast<int>(kAtoms.size()), o);
      }
  }
  const auto atoms = water_dimer_far();
  const Basis b = load_basis(atoms, "def2-svp");
  const Vec D = core_density(b, atoms);
  ExecOptions o;
  o.nthreads = 1;
  compare("water dimer def2-SVP", b, Terms{1, D, D, {0.5}, {-0.25}}, static_cast<int>(atoms.size()), o);
  MESSAGE("new vs old: worst max|d| / max|old| = " << worst);
}

TEST_CASE("coulomb_4c_gradient: screening, thread counts, argument checks (water dimer def2-SVP)") {
  const auto atoms = water_dimer_far();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    const Vec D = core_density(b, atoms), D2 = random_density(b, 5);
    Vec Da(D), Db(D);
    Da.insert(Da.end(), D2.begin(), D2.end());
    Db.insert(Db.end(), D.begin(), D.end());
    const Vec cj = {0.5, 0.3}, ck = {-0.25, -0.2};
    ExecOptions off, def1, def4, loose;
    off.screening = Screening::off();
    def1.nthreads = 1;
    def4.nthreads = 4;
    loose.screening.threshold = 1e-5;
    const Vec g_off = coulomb_4c_gradient(b, Da, Db, cj, ck, off);
    const Vec g1 = coulomb_4c_gradient(b, Da, Db, cj, ck, def1);
    const Vec g4 = coulomb_4c_gradient(b, Da, Db, cj, ck, def4);
    const Vec gl = coulomb_4c_gradient(b, Da, Db, cj, ck, loose);
    const double d_def = maxdiff(g1, g_off), d_loose = maxdiff(gl, g_off), S = max_abs(g_off);
    INFO("default vs off: " << d_def << ", loose vs off: " << d_loose << ", scale " << S);
    CHECK(bit_equal(g1, g4));
    CHECK(d_def <= 1e-11 * S);
    CHECK(!bit_equal(gl, g_off));  // the loose threshold does skip quartets
    CHECK(d_loose <= 1e-3 * S);
    check_sum_zero("water dimer", g_off);
    // erfc, 1 vs 4 threads
    def1.omega = def4.omega = -0.4;
    CHECK(bit_equal(coulomb_4c_gradient(b, Da, Db, cj, ck, def1), coulomb_4c_gradient(b, Da, Db, cj, ck, def4)));
  }
  // argument checks
  const Basis b = load_basis(atoms, "sto-3g");
  const Vec D(b.nbf() * b.nbf(), 0.1);
  std::vector<Shell> sh(b.input_shells().begin(), b.input_shells().end());
  sh[0].atom = -1;
  const Basis noatom(sh, Angular::Spherical);
  CHECK_THROWS_AS(coulomb_4c_gradient(noatom, D, D, Vec{1.0}, Vec{}), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_gradient(b, D, Vec(3), Vec{1.0}, Vec{}), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_gradient(b, D, D, Vec{1.0, 2.0}, Vec{}), std::invalid_argument);
  Vec out(3);
  CHECK_THROWS_AS(coulomb_4c_gradient(b, 1, D.data(), D.data(), nullptr, nullptr, 1, out.data()),
                  std::invalid_argument);  // natom too small
  // no coefficients: zero gradient
  const Vec z = coulomb_4c_gradient(b, D, D, Vec{}, Vec{});
  CHECK(max_abs(z) == 0.0);
}
