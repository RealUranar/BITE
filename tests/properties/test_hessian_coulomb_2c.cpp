// coulomb_2c_hessian (bite/hessians.hpp), no libcint (libcint blocks: tests/ref/test_ref_hessian_2c.cpp):
//  * 5-point central difference (h = 1e-3 bohr) of coulomb_2c_gradient over whole-atom displacements,
//    |H - H_FD| <= 1e-9 max|H|, omega 0 / erf 0.3 / erfc 0.3, spherical and Cartesian:
//    water + def2-universal-jkfit (contracted s-g) and a synthetic contracted aux basis with l = 0..8, general
//    contractions and two or three shells per atom;
//  * exact symmetry, translational invariance (row sums <= 1e-12 max|H|);
//  * bit-identical for 1, 3 and 8 threads; pointer and vector overloads agree; argument checks; C ABI.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/hessians.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec random_vector(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}

ExecOptions opts(int nthreads, double omega = 0.0) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  return o;
}

int natom_of(const Basis& b) {
  int n = 0;
  for (std::size_t s = 0; s < b.nshell(); ++s) n = std::max(n, b.shell(s).atom + 1);
  return n;
}

struct FdResult {
  double err, scale, asym, resid;
};

FdResult fd_check(const Basis& aux, double omega, unsigned seed) {
  const int natom = natom_of(aux);
  const std::size_t m = aux.nbf(), g = 3 * static_cast<std::size_t>(natom);
  const Vec c = random_vector(m, seed), c2 = random_vector(m, seed + 1);
  Vec H(g * g);
  coulomb_2c_hessian(aux, c.data(), c2.data(), natom, H.data(), opts(0, omega));
  const Vec F = fd_hessian(natom, 1e-3, [&](int a, int x, double d) {
    Vec gr(g);
    coulomb_2c_gradient(displace_atom(aux, a, x, d), c.data(), c2.data(), natom, gr.data(), opts(0, omega));
    return gr;
  });
  return {max_abs_diff(H, F), max_abs(H), max_asymmetry(H, natom), translation_residual(H, natom)};
}

void check_fd(const std::string& label, const FdResult& r) {
  MESSAGE(label << ": max|H - H_FD| = " << r.err << " (" << r.err / r.scale << " rel), max|H| = " << r.scale
                << ", asym " << r.asym << ", row-sum residual " << r.resid << " (" << r.resid / r.scale << " rel)");
  CHECK(r.scale > 0.0);
  CHECK(r.err <= 1e-9 * r.scale);
  CHECK(r.asym == 0.0);
  CHECK(r.resid <= 1e-12 * r.scale);
}

bool bit_equal(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

}  // namespace

TEST_CASE("coulomb_2c_hessian vs 5-point FD of coulomb_2c_gradient: water / def2-universal-jkfit") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    for (const double omega : {0.0, 0.3, -0.3})
      check_fd(std::string(ang == Angular::Spherical ? "sph" : "cart") + " omega " + std::to_string(omega),
               fd_check(aux, omega, 11));
  }
}

TEST_CASE("coulomb_2c_hessian vs 5-point FD of coulomb_2c_gradient: synthetic contracted aux, l = 0..8") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis aux = hessian_test_basis(ang);
    REQUIRE(aux.max_l() == 8);
    for (const double omega : {0.0, 0.3, -0.3})
      check_fd(std::string("synthetic ") + (ang == Angular::Spherical ? "sph" : "cart") + " omega " +
                   std::to_string(omega),
               fd_check(aux, omega, 21));
  }
}

TEST_CASE("coulomb_2c_hessian: bit-identical for 1, 3 and 8 threads; vector overload; c2 = c symmetric use") {
  const auto atoms = benzene();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const Vec c = random_vector(aux.nbf(), 31), c2 = random_vector(aux.nbf(), 32);
    for (const double omega : {0.0, -0.3}) {
      const Vec h1 = coulomb_2c_hessian(aux, c, c2, opts(1, omega));
      const Vec h3 = coulomb_2c_hessian(aux, c, c2, opts(3, omega));
      const Vec h8 = coulomb_2c_hessian(aux, c, c2, opts(8, omega));
      CHECK(bit_equal(h1, h3));
      CHECK(bit_equal(h1, h8));
      const int natom = static_cast<int>(atoms.size());
      REQUIRE(h1.size() == 9 * atoms.size() * atoms.size());
      Vec p(h1.size(), 7.0);  // overwritten
      coulomb_2c_hessian(aux, c.data(), c2.data(), natom, p.data(), opts(3, omega));
      CHECK(bit_equal(h1, p));
      CHECK(max_asymmetry(h1, natom) == 0.0);
      CHECK(translation_residual(h1, natom) <= 1e-12 * max_abs(h1));
      // swapping c and c2 leaves the (symmetric-operator) contraction unchanged up to rounding
      const Vec hs = coulomb_2c_hessian(aux, c2, c, opts(1, omega));
      CHECK(max_abs_diff(h1, hs) <= 1e-13 * max_abs(h1));
    }
  }
}

TEST_CASE("coulomb_2c_hessian: extra atoms without shells get zero rows; argument checks") {
  const auto atoms = water();
  const Basis aux = make_basis(atoms, load("def2-svp-rifit"), Angular::Spherical);
  const std::size_t m = aux.nbf();
  const Vec c = random_vector(m, 41), c2 = random_vector(m, 42);
  const Vec h3 = coulomb_2c_hessian(aux, c, c2);
  Vec h5(15 * 15, 1.0);
  coulomb_2c_hessian(aux, c.data(), c2.data(), 5, h5.data());
  for (std::size_t r = 0; r < 15; ++r)
    for (std::size_t col = 0; col < 15; ++col)
      CHECK(h5[r * 15 + col] == (r < 9 && col < 9 ? h3[r * 9 + col] : 0.0));
  Vec out(81);
  CHECK_THROWS_AS(coulomb_2c_hessian(aux, c.data(), c2.data(), 2, out.data()), std::invalid_argument);  // natom
  CHECK_THROWS_AS(coulomb_2c_hessian(aux, nullptr, c2.data(), 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_hessian(aux, c.data(), c2.data(), 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_hessian(aux, Vec(m - 1), c2), std::invalid_argument);
  std::vector<Shell> sh(aux.input_shells().begin(), aux.input_shells().end());
  sh[1].atom = -1;
  CHECK_THROWS_AS(coulomb_2c_hessian(Basis(sh, Angular::Spherical), c, c2), std::invalid_argument);
  // l = 9 is beyond the Hessian limit (l <= 8), although first derivatives allow it
  std::vector<Shell> hi = {Shell{9, {0, 0, 0}, {1.0}, {1.0}, 1, 0}, Shell{0, {1, 0, 0}, {1.0}, {1.0}, 1, 1}};
  const Basis bh(hi, Angular::Spherical);
  const Vec ch(bh.nbf(), 1.0);
  CHECK_THROWS_AS(coulomb_2c_hessian(bh, ch, ch), std::invalid_argument);
  // empty basis, natom 0 and 1
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  CHECK(coulomb_2c_hessian(empty, Vec{}, Vec{}).empty());
  Vec one(9, 3.0);
  coulomb_2c_hessian(empty, nullptr, nullptr, 1, one.data());
  CHECK(max_abs(one) == 0.0);
}

TEST_CASE("C ABI bite_coulomb_2c_hessian mirrors the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path =
      std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-universal-jkfit.gbs";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const std::size_t m = aux.nbf();
  const int64_t nm = static_cast<int64_t>(m);
  const Vec c = random_vector(m, 51), c2 = random_vector(m, 52);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.omega = -0.3;
  o.nthreads = 3;
  Vec h(81);
  CHECK(bite_coulomb_2c_hessian(hb, nullptr, 3, c.data(), nm, c2.data(), nm, h.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(h, coulomb_2c_hessian(aux, c, c2, opts(1, -0.3))));
  CHECK(bite_coulomb_2c_hessian(hb, nullptr, 3, c.data(), nm, c2.data(), nm, h.data(), 80, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_2c_hessian(hb, nullptr, 3, c.data(), nm - 1, c2.data(), nm, h.data(), 81, &o) != BITE_OK);
  // explicit shell atoms: everything on atom 0 of a 2-atom system -> zero Hessian
  std::vector<int64_t> sa(aux.nshell(), 0);
  Vec h2(36, 1.0);
  CHECK(bite_coulomb_2c_hessian(hb, sa.data(), 2, c.data(), nm, c2.data(), nm, h2.data(), 36, nullptr) == BITE_OK);
  CHECK(max_abs(h2) == 0.0);
  bite_basis_destroy(hb);
}

TEST_CASE("timing: coulomb_2c_hessian vs coulomb_2c_gradient, decane / def2-universal-jkfit" * doctest::skip()) {
  const auto atoms = decane();
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const Vec c = random_vector(aux.nbf(), 61), c2 = random_vector(aux.nbf(), 62);
  for (const int nt : {1, 8}) {
    auto best = [&](auto&& f) {
      double t = 1e300;
      for (int r = 0; r < 5; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      return t;
    };
    const double tg = best([&] { (void)coulomb_2c_gradient(aux, c, c2, opts(nt)); });
    const double th = best([&] { (void)coulomb_2c_hessian(aux, c, c2, opts(nt)); });
    MESSAGE("decane (" << atoms.size() << " atoms) / def2-universal-jkfit (" << aux.nshell() << " shells, "
                       << aux.nbf() << " functions), " << nt << " thread(s): gradient " << tg * 1e3
                       << " ms, hessian " << th * 1e3 << " ms = " << th / tg << " gradients; 5-point FD needs "
                       << 12 * atoms.size() << " gradients");
  }
}
