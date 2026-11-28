// coulomb_4c_gradient with l = 4 and l = 5 shells (test_jk_gradient.cpp stops at l = 3), no libcint:
//  * vs the contraction of the dense ip1 tensor coulomb_4c_deriv, spherical and cartesian, J-only / K-only /
//    two terms with Da != Db, omega 0 and 0.4, screening default and off;
//  * vs central finite differences of E = sum_t cj Tr(Da J[Db]) + ck Tr(Da K[Db]) from build_jk, densities fixed;
//  * sum over atoms = 0, 1 vs 3 threads bit-identical.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Pos = std::array<double, 3>;
const std::vector<Pos> kAtoms = {{0.0, 0.0, 0.0}, {1.7, 0.4, -0.3}, {-0.6, 1.5, 0.9}};

struct Spec {
  int atom;
  ShellSpec s;
};
// l = 4 on atom 0, l = 5 on atom 1, a small contracted s / p set on atom 2 (keeps n^4 of the dense tensor small)
const std::vector<Spec> kSpecs = {{0, {4, 1, 1}}, {1, {5, 1, 1}}, {2, {0, 2, 1}}, {2, {1, 1, 1}}};

Basis make_random(const std::vector<Pos>& at, Angular ang) {
  std::mt19937_64 rng(23);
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

std::vector<Terms> term_sets(const Basis& b) {
  const Vec D1 = random_density(b, 1), D2 = random_density(b, 2), D3 = random_density(b, 3);
  Vec two_a(D1), two_b(D2);
  two_a.insert(two_a.end(), D3.begin(), D3.end());
  two_b.insert(two_b.end(), D1.begin(), D1.end());
  return {
      {1, D1, D1, {0.7}, {}},                      // J only
      {1, D1, D2, {}, {-0.3}},                     // K only, Da != Db
      {2, two_a, two_b, {0.5, -0.8}, {-0.4, 0.3}}  // two terms, Da != Db
  };
}

}  // namespace

TEST_CASE("coulomb_4c_gradient l = 4, 5 vs contraction of the dense coulomb_4c_deriv tensor") {
  const int natom = static_cast<int>(kAtoms.size());
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const double omega : {0.0, 0.4}) {
      const Basis b = make_random(kAtoms, ang);
      const auto sets = term_sets(b);
      for (std::size_t k = 0; k < sets.size(); ++k) {
        if (omega != 0.0 && k != 2) continue;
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
          INFO(label << (off ? " screening off" : " default screening") << ": max|d| = " << d << ", scale " << S);
          CHECK(S > 0.0);
          CHECK(d <= 1e-10 * S);
          double s[3] = {0, 0, 0};
          for (std::size_t a = 0; a < g.size() / 3; ++a)
            for (std::size_t x = 0; x < 3; ++x) s[x] += g[3 * a + x];
          CHECK(std::max({std::fabs(s[0]), std::fabs(s[1]), std::fabs(s[2])}) <= 1e-10 * S);
        }
        ExecOptions o1 = o, o3 = o;
        o1.nthreads = 1;
        o3.nthreads = 3;
        CHECK(bit_equal(grad(b, sets[k], o1), grad(b, sets[k], o3)));
      }
    }
}

TEST_CASE("coulomb_4c_gradient l = 4, 5 vs finite differences of build_jk energies (densities fixed)") {
  const Basis b0 = make_random(kAtoms, Angular::Spherical);
  const Terms t = term_sets(b0)[2];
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
  CHECK(worst <= 1e-7 * max_abs(g));
}
