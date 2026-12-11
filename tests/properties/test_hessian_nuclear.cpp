// nuclear_hessian (bite/hessians.hpp), no libcint:
//  * against a 5-point central difference (h = 1e-3 bohr) of nuclear_gradient in every atom coordinate (shells AND
//    charges move with their atom), criterion max|H - H_FD| <= 1e-9 max|H| (design S6, piece 5); non-symmetric
//    weights; water/cc-pVQZ (s-g, nuclei as charges), COFNH2/def2-SVP (six atoms), synthetic generally contracted
//    shells l = 0..8, spherical and cartesian; charges on atoms with shells, on a shell-less atom, two on one atom,
//    one at the function centre of another atom (synthetic shells), fractional, zero, and fixed ones (charge_atom = -1);
//  * charge-charge blocks of charges on shell-less atoms = -q x contract_point_potential_hessian at the charge;
//  * exact symmetry; translational invariance sum_B H[A x][B y] = 0 (<= 1e-12 max|H|) when every charge is on an atom;
//  * weights: H(D) = H((D + D^T) / 2); bit-identical for 1, 3 and 8 threads;
//  * argument errors and conventions (empty charge_atom = charge k on atom k, natom of the vector overload);
//  * C ABI bite_nuclear_hessian (bit-identical to the C++ call).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"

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

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

// four different heavy atoms (C, O, N, F) + 2 H
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

// three atoms; general contractions (ncontr 2), l = 0..8; exponents in [0.2, 5]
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

// exact symmetry; if invariant, row sums. Returns max |row sum| / max|H| (-1 if not checked)
double check_structure(const std::string& label, const Vec& H, int natom, bool invariant) {
  const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
  REQUIRE(H.size() == n3 * n3);
  bool sym = true;
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (std::memcmp(&H[i * n3 + j], &H[j * n3 + i], sizeof(double)) != 0) sym = false;
  INFO(label << ": exact symmetry");
  CHECK(sym);
  if (!invariant) return -1.0;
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
  std::vector<PointCharge> q;
  std::vector<int> qa;  // empty: charge k on atom k
  int natom;
  bool invariant;
};

std::vector<Case> cases() {
  const BasisSet qz = load("cc-pvqz"), svp = load("def2-svp");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    // nuclei on their atoms (empty charge_atom)
    c.push_back({"water/cc-pVQZ" + tag, shells_of(make_basis(water(), qz, ang)), ang, nuclei(water()), {}, 3, true});
    // six atoms; plus a fractional charge on a shell-less atom 6 near (not at) the C centre and a fixed charge (-1).
    // (At the C centre the 5-point FD itself fails: the 1s density of def2-SVP carbon, exponent 1.2e3, varies on
    // 0.03 bohr and the truncation error of the diagonal d2/dC2 terms reaches 3e-7 max|H|; the analytic charge block
    // there matches -q x contract_point_potential_hessian to 1e-12, see the next test case.)
    {
      std::vector<PointCharge> q = nuclei(cofn());
      std::vector<int> qa = {0, 1, 2, 3, 4, 5};
      q.push_back({0.37, {q[0].position[0] + 0.6, q[0].position[1] - 0.4, q[0].position[2] + 0.5}});
      qa.push_back(6);
      q.push_back({-0.8, {1.0, 2.5, -1.5}});
      qa.push_back(-1);
      c.push_back({"COFNH2/def2-SVP + 2 charges" + tag, shells_of(make_basis(cofn(), svp, ang)), ang, q, qa, 7,
                   false});
    }
    // synthetic l <= 8 on atoms 0-2: charges on atoms 0, 1 (two: one at the centre, one off), 3 (no shells; at the
    // centre of atom 2), a zero charge on atom 2, all differentiated
    {
      const std::vector<Shell> s = synthetic_shells();
      std::vector<PointCharge> q = {{2.0, {0.0, 0.0, 0.0}},  {1.3, {1.4, 0.3, -0.2}}, {-0.6, {1.9, -0.4, 0.1}},
                                    {0.9, {-0.5, 1.6, 0.9}}, {0.0, {-0.5, 1.6, 0.9}}};
      c.push_back({"synthetic l<=8 + 5 charges" + tag, s, ang, q, {0, 1, 1, 3, 2}, 4, true});
    }
  }
  return c;
}

Vec gradient_displaced(const Case& c, const Vec& D, int A, int x, double st) {
  std::vector<Shell> s = c.shells;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  std::vector<PointCharge> q = c.q;
  for (std::size_t k = 0; k < q.size(); ++k) {
    const int a = c.qa.empty() ? static_cast<int>(k) : c.qa[k];
    if (a == A) q[k].position[static_cast<std::size_t>(x)] += st;
  }
  const Basis m(s, c.ang);
  Vec g(3 * static_cast<std::size_t>(c.natom));
  nuclear_gradient(m, q, D.data(), c.qa, c.natom, g.data());
  return g;
}

}  // namespace

TEST_CASE("nuclear_hessian vs 5-point FD of nuclear_gradient (h = 1e-3), symmetry, row sums") {
  constexpr double h = 1e-3, tol = 1e-9;
  unsigned seed = 500;
  for (const Case& c : cases()) {
    const Basis b(c.shells, c.ang);
    const Vec D = random_matrix(b.nbf(), ++seed);  // not symmetric
    Vec H(9 * static_cast<std::size_t>(c.natom) * static_cast<std::size_t>(c.natom));
    nuclear_hessian(b, c.q, D.data(), c.qa, c.natom, H.data());
    const Vec F = fd_hessian(c.natom, h, [&](int A, int x, double st) {
      return gradient_displaced(c, D, A, x, st);
    });
    double d = 0.0;
    for (std::size_t e = 0; e < H.size(); ++e) d = std::max(d, std::abs(H[e] - F[e]));
    const double S = maxabs(H);
    const std::string label = c.name + " N=" + std::to_string(b.nbf());
    const double inv = check_structure(label, H, c.natom, c.invariant);
    char rs[32] = "n/a (fixed charge)";
    if (inv >= 0.0) std::snprintf(rs, sizeof rs, "%.1e max|H|", inv);
    std::printf("[hessian_nuclear] %-46s max|H-FD| = %.2e = %.2e max|H| (max|H| %.3e), row sums %s\n", label.c_str(),
                d, d / S, S, rs);
    INFO(label << ": max|H - FD| = " << d << ", max|H| = " << S);
    CHECK(S > 0.0);
    CHECK(d <= tol * S);
  }
}

TEST_CASE("nuclear_hessian: charge blocks = -q x contract_point_potential_hessian (charges on shell-less atoms)") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(water(), load("def2-tzvp"), ang);
    const Vec D = random_matrix(b.nbf(), 31);
    // atoms 0-2 carry the shells; charges on atoms 3, 4, 5: off-centre, at the O centre, at an H centre
    const std::vector<PointCharge> q = {{1.7, {0.4, -1.1, 2.0}}, {-0.6, water()[0].position}, {2.5, water()[2].position}};
    const std::vector<int> qa = {3, 4, 5};
    const Vec H = nuclear_hessian(b, q, D, qa);
    REQUIRE(H.size() == 18 * 18);
    Vec pts;
    for (const PointCharge& c : q) pts.insert(pts.end(), c.position.begin(), c.position.end());
    const Vec E = contract_point_potential_hessian(b, pts, D);
    double d = 0.0, s = 0.0;
    for (std::size_t k = 0; k < 3; ++k)
      for (std::size_t u = 0; u < 3; ++u)
        for (std::size_t v = 0; v < 3; ++v) {
          static constexpr int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
          const double ref = -q[k].charge * E[6 * k + static_cast<std::size_t>(sym[u][v])];
          const double got = H[(3 * (3 + k) + u) * 18 + 3 * (3 + k) + v];
          d = std::max(d, std::abs(got - ref));
          s = std::max(s, std::abs(ref));
        }
    std::printf("[hessian_nuclear] water/def2-TZVP %s charge blocks vs -q contract_point_potential_hessian: %.2e of %.3e\n",
                ang == Angular::Spherical ? "sph " : "cart", d, s);
    CHECK(s > 0.0);
    CHECK(d <= 1e-12 * s);
    // the charge-charge blocks of two different charges are zero
    for (std::size_t k = 0; k < 3; ++k)
      for (std::size_t l = 0; l < 3; ++l)
        if (k != l)
          for (std::size_t u = 0; u < 3; ++u)
            for (std::size_t v = 0; v < 3; ++v) CHECK(H[(3 * (3 + k) + u) * 18 + 3 * (3 + l) + v] == 0.0);
    check_structure("water/def2-TZVP, charges on atoms 3-5", H, 6, true);
  }
}

TEST_CASE("nuclear_hessian: weights (D + D^T)/2, bit-identical for 1, 3, 8 threads") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  const std::vector<PointCharge> q = nuclei(benzene());
  const Vec D = random_matrix(n, 77);
  Vec Ds(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) Ds[i * n + j] = 0.5 * (D[i * n + j] + D[j * n + i]);
  const Vec H1 = nuclear_hessian(b, q, D, {}, threads(1));
  for (int nt : {3, 8}) {
    const Vec Hn = nuclear_hessian(b, q, D, {}, threads(nt));
    INFO("nuclear_hessian, " << nt << " threads vs 1");
    CHECK(Hn.size() == H1.size());
    CHECK(std::memcmp(Hn.data(), H1.data(), H1.size() * sizeof(double)) == 0);
  }
  const Vec Hs = nuclear_hessian(b, q, Ds, {}, threads(1));
  double d = 0.0;
  for (std::size_t e = 0; e < H1.size(); ++e) d = std::max(d, std::abs(H1[e] - Hs[e]));
  INFO("H(D) vs H((D + D^T)/2): " << d);
  CHECK(d <= 1e-13 * maxabs(H1));
  check_structure("benzene/def2-TZVP", H1, 12, true);
}

TEST_CASE("nuclear_hessian: argument errors and conventions") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf();
  const Vec D = random_matrix(n, 5);
  const std::vector<PointCharge> q = nuclei(water());
  Vec out(81, 1.0);
  const std::vector<int> qa_ok = {0, 1, 2}, qa_short = {0, 1}, qa_bad = {0, 1, 3}, qa_neg = {0, -2, 1};
  CHECK_THROWS_AS(nuclear_hessian(b, q, D.data(), {}, 2, out.data()), std::invalid_argument);  // natom too small
  CHECK_THROWS_AS(nuclear_hessian(b, q, D.data(), qa_short, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_hessian(b, q, D.data(), qa_bad, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_hessian(b, q, D.data(), qa_neg, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_hessian(b, q, nullptr, qa_ok, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_hessian(b, q, D.data(), qa_ok, 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_hessian(b, q, Vec(n * n - 1)), std::invalid_argument);
  std::vector<Shell> hi = synthetic_shells();
  hi[0].l = 9;
  const Basis bh(hi, Angular::Spherical);
  CHECK_THROWS_AS(nuclear_hessian(bh, q, random_matrix(bh.nbf(), 1)), std::invalid_argument);
  // empty charge_atom == {0, 1, 2}; the vector overload takes natom from the shells and charges
  nuclear_hessian(b, q, D.data(), qa_ok, 3, out.data());
  const Vec H = nuclear_hessian(b, q, D);
  REQUIRE(H.size() == 81);
  CHECK(std::memcmp(H.data(), out.data(), 81 * sizeof(double)) == 0);
  const std::vector<int> qa_far = {0, 1, 4};
  const Vec H5 = nuclear_hessian(b, q, D, qa_far);
  CHECK(H5.size() == 225);
  // no charges, or only zero / fixed charges: zero
  CHECK(maxabs(nuclear_hessian(b, {}, D)) == 0.0);
  const std::vector<PointCharge> qz = {{0.0, {0, 0, 0}}};
  CHECK(maxabs(nuclear_hessian(b, qz, D)) == 0.0);
  const std::vector<int> qa_fixed = {-1, -1, -1};
  Vec Hf(81);
  nuclear_hessian(b, q, D.data(), qa_fixed, 3, Hf.data());
  CHECK(maxabs(Hf) > 0.0);  // the shells still move in the field of the fixed charges
  // one atom with all shells and all charges: everything cancels
  std::vector<Shell> one = shells_of(b);
  for (Shell& x : one) x.atom = 0;
  const std::vector<int> qa_zero = {0, 0, 0};
  const Vec H1 = nuclear_hessian(Basis(one, Angular::Spherical), q, D, qa_zero);
  CHECK(H1.size() == 9);
  CHECK(maxabs(H1) == 0.0);
}

TEST_CASE("C ABI bite_nuclear_hessian mirrors the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  std::vector<int> Z;
  std::vector<double> xyz, charge;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    charge.push_back(static_cast<double>(a.Z));
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const std::vector<PointCharge> q = nuclei(atoms);
  const std::size_t n = b.nbf();
  const int64_t nn = static_cast<int64_t>(n * n);
  const Vec D = random_matrix(n, 71);  // not symmetric
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  Vec h(81);
  // charge_atom NULL: charge k on atom k
  CHECK(bite_nuclear_hessian(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nn, h.data(), 81, &o) ==
        BITE_OK);
  const Vec ref = nuclear_hessian(b, q, D, {}, threads(1));
  CHECK(std::memcmp(h.data(), ref.data(), 81 * sizeof(double)) == 0);
  // explicit charge atoms with a fixed charge (-1)
  const std::vector<int64_t> qa64 = {0, 1, -1};
  const std::vector<int> qa = {0, 1, -1};
  Vec ref2(81);
  nuclear_hessian(b, q, D.data(), qa, 3, ref2.data(), threads(1));
  CHECK(bite_nuclear_hessian(hb, nullptr, 3, 3, charge.data(), xyz.data(), qa64.data(), D.data(), nn, h.data(), 81,
                             &o) == BITE_OK);
  CHECK(std::memcmp(h.data(), ref2.data(), 81 * sizeof(double)) == 0);
  CHECK(bite_nuclear_hessian(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nn, h.data(), 80, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_nuclear_hessian(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nn - 1, h.data(), 81,
                             &o) != BITE_OK);
  const std::vector<int64_t> bad = {0, 1, 3};  // charge atom outside [-1, natom)
  CHECK(bite_nuclear_hessian(hb, nullptr, 3, 3, charge.data(), xyz.data(), bad.data(), D.data(), nn, h.data(), 81,
                             &o) != BITE_OK);
  // explicit shell and charge atoms: everything on atom 0 of a 2-atom system -> zero Hessian
  std::vector<int64_t> sa(b.nshell(), 0);
  const std::vector<int64_t> qa0 = {0, 0, 0};
  Vec h2(36, 1.0);
  CHECK(bite_nuclear_hessian(hb, sa.data(), 2, 3, charge.data(), xyz.data(), qa0.data(), D.data(), nn, h2.data(), 36,
                             nullptr) == BITE_OK);
  CHECK(maxabs(h2) == 0.0);
  bite_basis_destroy(hb);
}
