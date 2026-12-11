// coulomb_2c_hessian (bite/hessians.hpp) vs libcint int2c2e_ipip1 / int2c2e_ip1ip2
// (reference/libcint_adapter_hessian.hpp): every ordered shell pair, diagonal and one-atom pairs included, all
// blocks direct (no translational invariance on the reference side), contracted in plain loops.
// Tolerance |H - H_lc| <= 1e-10 max|H_lc|; omega 0 / erf 0.3 / erfc 0.3, spherical and Cartesian;
// water + def2-universal-jkfit (contracted s-g), the synthetic contracted l = 0..8 basis of fd_hessian.hpp,
// and HNCO + def2-universal-jkfit (four atoms).
#include <doctest.h>

#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "bite/bite.hpp"
#include "bite/hessians.hpp"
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

void check(const std::string& label, const Basis& aux, unsigned seed) {
  const Vec c = rand_vec(aux.nbf(), seed), c2 = rand_vec(aux.nbf(), seed + 7);
  for (const double omega : {0.0, 0.3, -0.3}) {
    ExecOptions o;
    o.omega = omega;
    const Vec H = coulomb_2c_hessian(aux, c, c2, o);
    const Vec R = ref::coulomb_2c_hessian(aux, c, c2, omega);
    const double d = max_abs_diff(H, R), s = max_abs(R);
    MESSAGE(label << " omega " << omega << ": max|H - H_libcint| = " << d << " (" << d / s << " rel), max|H| = " << s);
    CHECK(s > 0.0);
    CHECK(d <= 1e-10 * s);
  }
}

}  // namespace

TEST_CASE("coulomb_2c_hessian vs libcint int2c2e_ipip1 / ip1ip2") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string a = ang == Angular::Spherical ? "sph" : "cart";
    check("water/jkfit " + a, make_basis(water(), load("def2-universal-jkfit"), ang), 101);
    check("hnco/jkfit " + a, make_basis(hnco(), load("def2-universal-jkfit"), ang), 102);
    check("synthetic l<=8 " + a, hessian_test_basis(ang), 103);
  }
}
