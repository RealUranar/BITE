// coulomb_3c_deriv_bounds (bite/derivatives.hpp): element bounds for a consumer's DerivEngine::coulomb (ab|P) loop.
//  (1) every element of the nine blocks is below bound(k, p) (water def2-SVP / def2-universal-jkfit, spherical and
//      cartesian, omega 0 and +-0.3, pairs in both orders);
//  (2) density-weighted screening of a contraction loop (propane def2-SVP / jkfit, weight u_mu u_nu v_P as in the
//      rigrad bench): every skipped triple changes every gradient element by less than the threshold, and the whole
//      gradient by at most (skipped triples) x threshold.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

}  // namespace

TEST_CASE("coulomb_3c_deriv_bounds bound every element of DerivEngine::coulomb(a, b, P)") {
  const std::vector<Atom> atoms = water();
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const double omega : {0.0, 0.3, -0.3}) {
      const Basis orb = make_basis(atoms, svp, ang), aux = make_basis(atoms, jk, ang);
      std::vector<ShellPair> pairs;
      for (std::uint32_t i = 0; i < orb.nshell(); ++i)
        for (std::uint32_t j = 0; j < orb.nshell(); ++j) pairs.push_back({i, j});  // both orders
      ExecOptions opt;
      opt.omega = omega;
      const Coulomb3cDerivBounds B = coulomb_3c_deriv_bounds(orb, pairs, aux, opt);
      REQUIRE(B.pair_q.size() == pairs.size());
      REQUIRE(B.aux_q.size() == aux.nshell());
      DerivEngine eng(ang);
      double worst = 0.0;  // max |element| / bound
      for (std::size_t k = 0; k < pairs.size(); ++k)
        for (std::size_t p = 0; p < aux.nshell(); ++p) {
          const std::span<const double> d = eng.coulomb(orb.shell(pairs[k].i), orb.shell(pairs[k].j), aux.shell(p), omega);
          double m = 0.0;
          for (double x : d) m = std::max(m, std::fabs(x));
          const double b = B(k, p);
          REQUIRE(b > 0.0);
          worst = std::max(worst, m / b);
        }
      INFO(std::string(ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << ": max |element| / bound " << worst);
      CHECK(worst <= 1.0 + 1e-10);
      MESSAGE("coulomb_3c_deriv_bounds water ", std::string(ang == Angular::Spherical ? "sph" : "cart"), " omega ", omega,
              ": max |element| / bound = ", worst);
    }
  // invalid input
  const Basis orb = make_basis(atoms, svp, Angular::Spherical), aux = make_basis(atoms, jk, Angular::Spherical);
  const std::vector<ShellPair> bad{{static_cast<std::uint32_t>(orb.nshell()), 0}};
  CHECK_THROWS_AS(coulomb_3c_deriv_bounds(orb, bad, aux), std::invalid_argument);
  const Basis auxc = make_basis(atoms, jk, Angular::Cartesian);
  CHECK_THROWS_AS(coulomb_3c_deriv_bounds(orb, {}, auxc), std::invalid_argument);
}

TEST_CASE("density-weighted screening with coulomb_3c_deriv_bounds: error per skipped triple below the threshold") {
  const std::vector<Atom> atoms = alkane(3);
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const int natom = static_cast<int>(atoms.size());
  std::vector<ShellPair> pairs;
  for (std::uint32_t i = 0; i < orb.nshell(); ++i)
    for (std::uint32_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  const Coulomb3cDerivBounds B = coulomb_3c_deriv_bounds(orb, pairs, aux);
  std::mt19937_64 rng(5050);
  bite::testing::uniform_real_distribution<double> ud(-1.0, 1.0);
  std::vector<double> u(orb.nbf()), v(aux.nbf());
  for (double& x : u) x = ud(rng);
  for (double& x : v) x = ud(rng);
  DerivEngine eng(orb.angular());
  for (const double tau : {1e-9, 1e-6}) {
    std::vector<double> gfull(3 * static_cast<std::size_t>(natom), 0.0), gscr(gfull.size(), 0.0), t(gfull.size());
    long skipped = 0, total = 0;
    double worst = 0.0;  // max over skipped triples of max |change of a gradient element| / tau
    for (std::size_t k = 0; k < pairs.size(); ++k) {
      const ShellView sa = orb.shell(pairs[k].i), sb = orb.shell(pairs[k].j);
      const std::size_t fa = sa.nfunc, fb = sb.nfunc;
      const double w = pairs[k].i == pairs[k].j ? 1.0 : 2.0;
      for (std::size_t p = 0; p < aux.nshell(); ++p) {
        const ShellView sp = aux.shell(p);
        const std::size_t fp = sp.nfunc, blk = fa * fb * fp;
        double gsum = 0.0;  // sum |Gamma| over the block
        for (std::size_t a = 0; a < fa; ++a)
          for (std::size_t b = 0; b < fb; ++b)
            for (std::size_t q = 0; q < fp; ++q) gsum += std::fabs(u[sa.offset + a] * u[sb.offset + b] * v[sp.offset + q]);
        const bool skip = std::fabs(w) * B(k, p) * gsum < tau;
        const std::span<const double> d = eng.coulomb(sa, sb, sp);
        std::fill(t.begin(), t.end(), 0.0);
        const int atom[3] = {sa.atom, sb.atom, sp.atom};
        for (int cx = 0; cx < 9; ++cx) {
          double s = 0.0;
          for (std::size_t a = 0; a < fa; ++a)
            for (std::size_t b = 0; b < fb; ++b)
              for (std::size_t q = 0; q < fp; ++q)
                s += u[sa.offset + a] * u[sb.offset + b] * v[sp.offset + q] * d[static_cast<std::size_t>(cx) * blk + (a * fb + b) * fp + q];
          t[3 * static_cast<std::size_t>(atom[cx / 3]) + static_cast<std::size_t>(cx % 3)] += w * s;
        }
        ++total;
        for (std::size_t e = 0; e < t.size(); ++e) gfull[e] += t[e];
        if (skip) {
          ++skipped;
          for (double x : t) worst = std::max(worst, std::fabs(x) / tau);
        } else {
          for (std::size_t e = 0; e < t.size(); ++e) gscr[e] += t[e];
        }
      }
    }
    double err = 0.0;
    for (std::size_t e = 0; e < gfull.size(); ++e) err = std::max(err, std::fabs(gfull[e] - gscr[e]));
    INFO("tau " << tau << ": skipped " << skipped << " of " << total << ", worst triple " << worst << " tau, gradient error " << err);
    CHECK(skipped > 0);
    CHECK(worst < 1.0);
    CHECK(err <= static_cast<double>(skipped) * tau);
    MESSAGE("density-weighted screening propane def2-SVP tau ", tau, ": skipped ", skipped, " of ", total,
            " triples, worst skipped triple ", worst, " tau, max gradient error ", err, " (", err / tau, " tau)");
  }
}
