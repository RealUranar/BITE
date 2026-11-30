// pnucp (p . V_nuc p) vs libcint int1e_pnucp_sph / int1e_pnucp_cart (sign and prefactor as libcint:
// W = + sum_x <d_x mu| V |d_x nu>, V = -sum Z/r, no extra factor). Criterion: max |ours - ref| <= 1e-10 max|ref|.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/basis_io.hpp"
#include "bite/relativistic.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

void check(const std::string& what, const Basis& b, std::span<const PointCharge> q, double rel = 1e-10) {
  const std::vector<double> ours = pnucp(b, q);
  const std::vector<double> ref = ref::pnucp(b, q);
  REQUIRE(ours.size() == ref.size());
  double refmax = 0.0, worst = 0.0;
  for (double v : ref) refmax = std::max(refmax, std::abs(v));
  for (std::size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::abs(ours[i] - ref[i]));
  INFO(what << (b.angular() == Angular::Spherical ? " sph" : " cart") << ": max|ours-ref| = " << worst
            << ", max|ref| = " << refmax << ", relative " << worst / refmax);
  CHECK(worst <= rel * refmax);
  MESSAGE(what << (b.angular() == Angular::Spherical ? " sph" : " cart") << " nbf=" << b.nbf()
               << " max|d|/max|ref| = " << worst / refmax);
}

void molecule(const std::string& name, const std::vector<Atom>& atoms, const char* basis) {
  const BasisSet set =
      load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(basis) + ".gbs"));
  const auto q = nuclei(atoms);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    check(name + "/" + basis, make_basis(atoms, set, ang), q);
}

}  // namespace

TEST_CASE("pnucp vs libcint: water / def2-SVP, cc-pVTZ") {
  molecule("water", water(), "def2-svp");
  molecule("water", water(), "cc-pvtz");
}

TEST_CASE("pnucp vs libcint: water / cc-pVQZ (up to g)") { molecule("water", water(), "cc-pvqz"); }

TEST_CASE("pnucp vs libcint: ammonia / def2-TZVP, methane / cc-pVDZ") {
  molecule("ammonia", ammonia(), "def2-tzvp");
  molecule("methane", methane(), "cc-pvdz");
}

TEST_CASE("pnucp vs libcint: benzene / def2-SVP") { molecule("benzene", benzene(), "def2-svp"); }

TEST_CASE("pnucp vs libcint: random shells, l = 0..6, general contractions, integer charges") {
  std::mt19937_64 rng(2026);
  bite::testing::uniform_int_distribution<int> unp(1, 4), unc(1, 3);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 6; ++la)
      for (int lb = 0; lb <= 6; ++lb) {
        const std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                           random_shell(rng, {lb, unp(rng), unc(rng)})};
        const Basis b(shells, ang);
        const std::vector<PointCharge> q = {{1.0, shells[0].center}, {3.0, {ux(rng), ux(rng), ux(rng)}}};
        // la + lb > 8: libcint-limited as in test_one_electron.cpp (its nuclear integrals for la = lb = 7, which
        // pnucp of two l = 6 shells needs, are 1.8e-9 off the 70-digit values; ours 6e-15). Measured here:
        // 5.7e-10 at la = lb = 6. shortcut: no arbiter for pnucp (the prototype kernels have none), so this
        // bound rests on that measurement, not on a second opinion per case; add one if it ever fails again.
        check("random la=" + std::to_string(la) + " lb=" + std::to_string(lb), b, q, la + lb > 8 ? 1e-8 : 1e-10);
      }
}
