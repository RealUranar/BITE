// overlap_hessian / kinetic_hessian (bite/hessians.hpp), no libcint:
//  * against a 5-point central difference (h = 1e-3 bohr) of overlap_gradient / kinetic_gradient in every atom
//    coordinate, criterion max|H - H_FD| <= 1e-9 max|H| (design S6, piece 2); non-symmetric weights;
//    water/cc-pVQZ (s-g, segmented and general contractions, several shells per atom), spherical and cartesian,
//    and synthetic generally contracted shells l = 0..8 on three atoms;
//  * exact symmetry, translational invariance sum_B H[A x][B y] = 0 (<= 1e-12 max|H|);
//  * weights: H(W) = H((W + W^T) / 2);
//  * bit-identical for 1, 3 and 8 threads;
//  * argument errors;
//  * C ABI bite_overlap_hessian / bite_kinetic_hessian (bit-identical to the C++ calls).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

Vec random_matrix(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

ExecOptions threads(int n) {
  ExecOptions o;
  o.nthreads = n;
  return o;
}

// three atoms; per atom several shells, general contractions (ncontr 2), l = 0..8; exponents in [0.2, 5]
std::vector<Shell> synthetic_shells() {
  struct Spec {
    int atom, l, nprim, ncontr;
  };
  const Spec specs[] = {{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {0, 8, 1, 1}, {1, 2, 2, 2}, {1, 3, 1, 1},
                        {1, 6, 2, 1}, {2, 5, 2, 1}, {2, 7, 1, 1}, {2, 1, 3, 2}, {2, 0, 1, 1}};
  const double pos[3][3] = {{0.0, 0.0, 0.0}, {1.4, 0.3, -0.2}, {-0.5, 1.6, 0.9}};
  std::mt19937_64 rng(4711);
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.2), std::log(5.0));
  bite::testing::uniform_real_distribution<double> uc(0.2, 1.0);
  std::vector<Shell> s;
  for (const Spec& sp : specs) {
    Shell sh;
    sh.l = sp.l;
    sh.atom = sp.atom;
    sh.ncontr = sp.ncontr;
    sh.center = {pos[sp.atom][0], pos[sp.atom][1], pos[sp.atom][2]};
    for (int p = 0; p < sp.nprim; ++p) {
      const double e = std::exp(ulog(rng));
      sh.exponents.push_back(e);
    }
    for (int k = 0; k < sp.nprim * sp.ncontr; ++k) {
      const double c = uc(rng);
      sh.coefficients.push_back(c);
    }
    s.push_back(sh);
  }
  return s;
}

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

int natom_of(const std::vector<Shell>& s) {
  int m = -1;
  for (const Shell& x : s) m = std::max(m, x.atom);
  return m + 1;
}

// exact symmetry and row sums; returns max |row sum| / max|H|
double check_structure(const std::string& label, const Vec& H, int natom) {
  const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
  REQUIRE(H.size() == n3 * n3);
  bool sym = true;
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (std::memcmp(&H[i * n3 + j], &H[j * n3 + i], sizeof(double)) != 0) sym = false;
  INFO(label << ": exact symmetry");
  CHECK(sym);
  double rs = 0.0;
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t y = 0; y < 3; ++y) {
      double s = 0.0;
      for (int B = 0; B < natom; ++B) s += H[i * n3 + 3 * static_cast<std::size_t>(B) + y];
      rs = std::max(rs, std::abs(s));
    }
  const double rel = rs / std::max(maxabs(H), 1e-300);
  INFO(label << ": max |sum_B H[A x][B y]| = " << rs << " (" << rel << " of max|H|)");
  CHECK(rel <= 1e-12);
  return rel;
}

struct Case {
  std::string name;
  std::vector<Shell> shells;
  Angular ang;
};

std::vector<Case> cases() {
  const BasisSet qz = load("cc-pvqz");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const char* tag = ang == Angular::Spherical ? "sph" : "cart";
    c.push_back({std::string("water/cc-pVQZ ") + tag, shells_of(make_basis(water(), qz, ang)), ang});
    c.push_back({std::string("synthetic l<=8 ") + tag, synthetic_shells(), ang});
  }
  return c;
}

}  // namespace

TEST_CASE("overlap_hessian / kinetic_hessian vs 5-point FD of the gradients (h = 1e-3), symmetry, row sums") {
  constexpr double h = 1e-3, tol = 1e-9;
  unsigned seed = 300;
  for (const Case& c : cases()) {
    const Basis b(c.shells, c.ang);
    const int natom = natom_of(c.shells);
    const Vec W = random_matrix(b.nbf(), ++seed);  // not symmetric
    for (int kind = 0; kind < 2; ++kind) {
      const char* what = kind == 0 ? "overlap" : "kinetic";
      const Vec H = kind == 0 ? overlap_hessian(b, W) : kinetic_hessian(b, W);
      const Vec F = fd_hessian_shells(c.shells, natom, h, [&](const std::vector<Shell>& s) {
        const Basis m(s, c.ang);
        return kind == 0 ? overlap_gradient(m, W) : kinetic_gradient(m, W);
      });
      double d = 0.0;
      for (std::size_t e = 0; e < H.size(); ++e) d = std::max(d, std::abs(H[e] - F[e]));
      const double S = maxabs(H);
      const std::string label = c.name + " N=" + std::to_string(b.nbf()) + " " + what + "_hessian";
      const double inv = check_structure(label, H, natom);
      std::printf("[hessian_1e] %-46s max|H-FD| = %.2e = %.2e max|H| (max|H| %.3e), row sums %.1e max|H|\n",
                  label.c_str(), d, d / S, S, inv);
      INFO(label << ": max|H - FD| = " << d << ", max|H| = " << S);
      CHECK(S > 0.0);
      CHECK(d <= tol * S);
    }
  }
}

TEST_CASE("overlap_hessian / kinetic_hessian: weights (W + W^T)/2, bit-identical for 1, 3, 8 threads") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  const Vec W = random_matrix(n, 77);
  Vec Ws(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) Ws[i * n + j] = 0.5 * (W[i * n + j] + W[j * n + i]);
  for (int kind = 0; kind < 2; ++kind) {
    auto f = [&](const Vec& M, int nt) { return kind == 0 ? overlap_hessian(b, M, threads(nt)) : kinetic_hessian(b, M, threads(nt)); };
    const Vec H1 = f(W, 1);
    for (int nt : {3, 8}) {
      const Vec Hn = f(W, nt);
      INFO((kind == 0 ? "overlap" : "kinetic") << "_hessian, " << nt << " threads vs 1");
      CHECK(Hn.size() == H1.size());
      CHECK(std::memcmp(Hn.data(), H1.data(), H1.size() * sizeof(double)) == 0);
    }
    const Vec Hs = f(Ws, 1);
    double d = 0.0;
    for (std::size_t e = 0; e < H1.size(); ++e) d = std::max(d, std::abs(H1[e] - Hs[e]));
    INFO("H(W) vs H((W + W^T)/2): " << d);
    CHECK(d <= 1e-13 * maxabs(H1));
    check_structure("benzene/def2-TZVP", H1, 12);
  }
}

TEST_CASE("overlap_hessian / kinetic_hessian: argument errors, empty and one-atom cases") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  const Vec W = random_matrix(n, 5);
  Vec out(81, 1.0);
  CHECK_THROWS_AS(overlap_hessian(b, W.data(), 2, out.data()), std::invalid_argument);  // natom too small
  CHECK_THROWS_AS(kinetic_hessian(b, W.data(), -1, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(overlap_hessian(b, nullptr, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(overlap_hessian(b, W.data(), 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(overlap_hessian(b, Vec(n * n - 1)), std::invalid_argument);
  std::vector<Shell> s = shells_of(b);
  s[0].atom = -1;
  CHECK_THROWS_AS(kinetic_hessian(Basis(s, Angular::Spherical), W), std::invalid_argument);
  std::vector<Shell> hi = synthetic_shells();
  hi[0].l = 9;
  CHECK_THROWS_AS(overlap_hessian(Basis(hi, Angular::Spherical), random_matrix(Basis(hi, Angular::Spherical).nbf(), 1)),
                  std::invalid_argument);
  // natom larger than needed: extra atoms get zero rows / columns, the rest is unchanged
  overlap_hessian(b, W.data(), 3, out.data());
  Vec big(16 * 9, 1.0);
  overlap_hessian(b, W.data(), 4, big.data());
  for (std::size_t i = 0; i < 12; ++i)
    for (std::size_t j = 0; j < 12; ++j) {
      const double ref = (i < 9 && j < 9) ? out[i * 9 + j] : 0.0;
      CHECK(big[i * 12 + j] == ref);
    }
  // one atom: everything cancels (all shell pairs on that atom)
  std::vector<Shell> one = shells_of(b);
  for (Shell& x : one) x.atom = 0;
  const Vec H1 = kinetic_hessian(Basis(one, Angular::Spherical), W);
  CHECK(H1.size() == 9);
  CHECK(maxabs(H1) == 0.0);
}

TEST_CASE("C ABI bite_overlap_hessian / bite_kinetic_hessian mirror the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  const int64_t nn = static_cast<int64_t>(n * n);
  const Vec W = random_matrix(n, 61);  // not symmetric
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  for (int kind = 0; kind < 2; ++kind) {
    INFO((kind == 0 ? "bite_overlap_hessian" : "bite_kinetic_hessian"));
    auto* cf = kind == 0 ? &bite_overlap_hessian : &bite_kinetic_hessian;
    const Vec ref = kind == 0 ? overlap_hessian(b, W, threads(1)) : kinetic_hessian(b, W, threads(1));
    Vec h(81);
    CHECK(cf(hb, nullptr, 3, W.data(), nn, h.data(), 81, &o) == BITE_OK);
    CHECK(std::memcmp(h.data(), ref.data(), 81 * sizeof(double)) == 0);
    CHECK(cf(hb, nullptr, 3, W.data(), nn, h.data(), 80, &o) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(cf(hb, nullptr, 3, W.data(), nn - 1, h.data(), 81, &o) != BITE_OK);
    // explicit shell atoms: everything on atom 0 of a 2-atom system -> zero Hessian
    std::vector<int64_t> sa(b.nshell(), 0);
    Vec h2(36, 1.0);
    CHECK(cf(hb, sa.data(), 2, W.data(), nn, h2.data(), 36, nullptr) == BITE_OK);
    CHECK(maxabs(h2) == 0.0);
    sa[0] = 2;  // outside [0, natom)
    CHECK(cf(hb, sa.data(), 2, W.data(), nn, h2.data(), 36, nullptr) != BITE_OK);
  }
  bite_basis_destroy(hb);
}
