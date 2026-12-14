// coulomb_3c_hessian (bite/hessians.hpp) vs the libcint-assembled Hessian (reference/libcint_adapter_hessian.hpp:
// int3c2e_ipip1 / ipvip1 / ip1ip2 / ipip2 for every ordered orbital shell pair and every auxiliary shell, all 45
// components direct, contracted in plain loops). Non-symmetric density, random fit coefficients.
// Tolerance |H - H_lc| <= 1e-10 max|H_lc|; omega 0 / erf 0.3 / erfc 0.3, spherical and Cartesian; water def2-SVP and
// HNCO def2-SVP (four atoms) with def2-universal-jkfit.
#include <doctest.h>

#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "bite/hessians.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "libcint_adapter_hessian.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec rand_vec(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}

std::vector<Atom> hnco() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(1, -0.95, 0.80, 0.0), atom_ang(7, 0, 0.35, 0.05), atom_ang(6, 1.18, 0, -0.03),
          atom_ang(8, 2.35, -0.20, 0.0)};
}

void check(const std::string& label, const std::vector<Atom>& atoms, Angular ang, unsigned seed) {
  const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
  const Vec D = rand_vec(orb.nbf() * orb.nbf(), seed), c = rand_vec(aux.nbf(), seed + 7);
  for (const double omega : {0.0, 0.3, -0.3}) {
    ExecOptions o;
    o.omega = omega;
    const Vec H = coulomb_3c_hessian(orb, aux, D, c, o);
    const Vec R = ref::coulomb_3c_hessian(orb, aux, D, c, omega);
    const double d = max_abs_diff(H, R), s = max_abs(R);
    MESSAGE(label << " omega " << omega << ": max|H - H_libcint| = " << d << " (" << d / s << " rel), max|H| = " << s
                  << ", libcint row-sum residual " << translation_residual(R, static_cast<int>(atoms.size())) / s
                  << " rel");
    CHECK(s > 0.0);
    CHECK(d <= 1e-10 * s);
  }
}

}  // namespace

TEST_CASE("coulomb_3c_hessian vs libcint int3c2e_ipip1 / ipvip1 / ip1ip2 / ipip2 (assembled)") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string a = ang == Angular::Spherical ? "sph" : "cart";
    check("water/SVP/jkfit " + a, water(), ang, 201);
    check("hnco/SVP/jkfit " + a, hnco(), ang, 202);
  }
}
