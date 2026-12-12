// nuclear_deriv_atoms (bite/hessians.hpp), no libcint:
//  * against a 5-point central difference (h = 1e-3 bohr) of nuclear() in every atom coordinate (shells AND charges
//    of the atom move), criterion max|out - FD| <= 1e-9 max|out| (design S6, piece 7); water/cc-pVQZ (s-g, nuclei),
//    COFNH2/def2-SVP (six atoms, a charge on a shell-less atom, a fixed one), synthetic generally contracted shells
//    l = 0..9, spherical and cartesian; charges on atoms with shells, on a shell-less atom, two on one atom, a zero one;
//  * sum_mn D_mn out[A x] = nuclear_gradient (non-symmetric D) to 1e-12 max|g|;
//  * translational invariance: sum_A out[A x] = 0 (<= 1e-12 max|out|) with every charge on an atom, and
//    = -(sum over the fixed charges of dV/dC_x) (DerivEngine::nuclear_all, l+-1 method) otherwise;
//  * all charges fixed: out[A] = function part from nuclear_deriv (ip1 form) and its transpose;
//  * exact symmetry in mu, nu; bit-identical for 1, 3 and 8 threads; atom subsets, order, repeats, atoms without
//    shells or charges; argument errors;
//  * C ABI bite_nuclear_deriv_atoms (bit-identical to the C++ call).
#include <doctest.h>

#include <algorithm>
#include <chrono>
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

std::vector<int> iota(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = i;
  return v;
}

// four different heavy atoms (C, O, N, F) + 2 H
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

// three atoms; general contractions (ncontr 2), l = 0..9; exponents in [0.2, 5]
std::vector<Shell> synthetic_shells() {
  struct Spec {
    int atom, l, nprim, ncontr;
  };
  const Spec specs[] = {{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {0, 8, 1, 1}, {1, 2, 2, 2}, {1, 3, 1, 1},
                        {1, 6, 2, 1}, {1, 9, 1, 1}, {2, 5, 2, 1}, {2, 7, 1, 1}, {2, 1, 3, 2}, {2, 0, 1, 1}};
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

struct Case {
  std::string name;
  std::vector<Shell> shells;
  Angular ang;
  std::vector<PointCharge> q;
  std::vector<int> qa;  // empty: charge k on atom k
  int natom;
  bool invariant;  // every charge on an atom
};

std::vector<Case> cases() {
  const BasisSet qz = load("cc-pvqz"), svp = load("def2-svp");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"water/cc-pVQZ" + tag, shells_of(make_basis(water(), qz, ang)), ang, nuclei(water()), {}, 3, true});
    // six atoms; a fractional charge on the shell-less atom 6 near (not at) the C centre, and a fixed charge (-1)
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
    // synthetic l <= 9 on atoms 0-2: charges on atoms 0, 1 (two: one at the centre, one off), 3 (no shells; at the
    // centre of atom 2), a zero charge on atom 2
    {
      std::vector<PointCharge> q = {{2.0, {0.0, 0.0, 0.0}},  {1.3, {1.4, 0.3, -0.2}}, {-0.6, {1.9, -0.4, 0.1}},
                                    {0.9, {-0.5, 1.6, 0.9}}, {0.0, {-0.5, 1.6, 0.9}}};
      c.push_back({"synthetic l<=9 + 5 charges" + tag, synthetic_shells(), ang, q, {0, 1, 1, 3, 2}, 4, true});
    }
  }
  return c;
}

int qatom(const Case& c, std::size_t k) { return c.qa.empty() ? static_cast<int>(k) : c.qa[k]; }

Vec nuclear_displaced(const Case& c, int A, int x, double st) {
  std::vector<Shell> s = c.shells;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  std::vector<PointCharge> q = c.q;
  for (std::size_t k = 0; k < q.size(); ++k)
    if (qatom(c, k) == A) q[k].position[static_cast<std::size_t>(x)] += st;
  return nuclear(Basis(s, c.ang), q);
}

// exact symmetry of every matrix [K][3][n][n]
bool exactly_symmetric(const Vec& out, std::size_t n) {
  const std::size_t nm = out.size() / (n * n);
  for (std::size_t m = 0; m < nm; ++m)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (std::memcmp(&out[m * n * n + i * n + j], &out[m * n * n + j * n + i], sizeof(double)) != 0) return false;
  return true;
}

// sum over every atom of out[A x]; out holds natom atoms in order
Vec atom_sum(const Vec& out, int natom, std::size_t n) {
  Vec s(3 * n * n, 0.0);
  for (int A = 0; A < natom; ++A)
    for (std::size_t e = 0; e < 3 * n * n; ++e) s[e] += out[static_cast<std::size_t>(A) * 3 * n * n + e];
  return s;
}

// -(sum over the given charges of dV/dC_x), [3][n][n], from DerivEngine::nuclear_all (independent l+-1 method)
Vec minus_charge_deriv(const Basis& b, const std::vector<PointCharge>& q) {
  const std::size_t n = b.nbf(), nq = q.size();
  Vec r(3 * n * n, 0.0);
  DerivEngine eng(b.angular());
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      const ShellView a = b.shell(i), c = b.shell(j);
      const std::span<const double> blk = eng.nuclear_all(a, c, q);
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(c.nfunc);
      for (std::size_t k = 0; k < nq; ++k)
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t f = 0; f < di; ++f)
            for (std::size_t g = 0; g < dj; ++g)
              r[x * n * n + (a.offset + f) * n + c.offset + g] -= blk[((2 + k) * 3 + x) * di * dj + f * dj + g];
    }
  return r;
}

}  // namespace

TEST_CASE("nuclear_deriv_atoms vs 5-point FD of nuclear() (h = 1e-3), symmetry, gradient, invariance") {
  constexpr double h = 1e-3, tol = 1e-9;
  unsigned seed = 700;
  for (const Case& c : cases()) {
    const Basis b(c.shells, c.ang);
    const std::size_t n = b.nbf(), nn = n * n;
    const std::vector<int> atoms = iota(c.natom);
    Vec out(static_cast<std::size_t>(c.natom) * 3 * nn);
    nuclear_deriv_atoms(b, c.q, c.qa, atoms, out.data());
    const std::string label = c.name + " N=" + std::to_string(n);
    INFO(label);
    CHECK(exactly_symmetric(out, n));
    // FD of nuclear()
    double d = 0.0;
    const double S = maxabs(out);
    const double step[4] = {-2 * h, -h, h, 2 * h}, coef[4] = {1.0, -8.0, 8.0, -1.0};
    for (int A = 0; A < c.natom; ++A)
      for (int x = 0; x < 3; ++x) {
        Vec fd(nn, 0.0);
        for (int s = 0; s < 4; ++s) {
          const Vec V = nuclear_displaced(c, A, x, step[s]);
          for (std::size_t e = 0; e < nn; ++e) fd[e] += coef[s] * V[e];
        }
        const double* o = out.data() + (3 * static_cast<std::size_t>(A) + static_cast<std::size_t>(x)) * nn;
        for (std::size_t e = 0; e < nn; ++e) d = std::max(d, std::abs(o[e] - fd[e] / (12 * h)));
      }
    // sum D out = nuclear_gradient
    const Vec D = random_matrix(n, ++seed);
    Vec g(3 * static_cast<std::size_t>(c.natom));
    nuclear_gradient(b, c.q, D.data(), c.qa, c.natom, g.data());
    double dg = 0.0;
    for (std::size_t m = 0; m < g.size(); ++m) {
      double s = 0.0;
      for (std::size_t e = 0; e < nn; ++e) s += D[e] * out[m * nn + e];
      dg = std::max(dg, std::abs(s - g[m]));
    }
    const double G = maxabs(g);
    // translational invariance
    Vec ts = atom_sum(out, c.natom, n);
    if (!c.invariant) {
      std::vector<PointCharge> fixed;
      for (std::size_t k = 0; k < c.q.size(); ++k)
        if (qatom(c, k) < 0) fixed.push_back(c.q[k]);
      const Vec ref = minus_charge_deriv(b, fixed);
      for (std::size_t e = 0; e < ts.size(); ++e) ts[e] -= ref[e];
    }
    const double ti = maxabs(ts);
    std::printf("[deriv_atoms_nuclear] %-42s max|out-FD| = %.2e max|out| (max|out| %.3e); |D.out - grad| = %.1e max|g|; "
                "sum_A out %s = %.1e max|out|\n",
                label.c_str(), d / S, S, dg / G, c.invariant ? "" : "+ dV/dC(fixed)", ti / S);
    CHECK(S > 0.0);
    CHECK(d <= tol * S);
    CHECK(dg <= 1e-12 * G);
    CHECK(ti <= 1e-12 * S);
  }
}

TEST_CASE("nuclear_deriv_atoms: every charge fixed -> function part of nuclear_deriv (ip1) and its transpose") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(cofn(), load("def2-tzvp"), ang);
    const std::size_t n = b.nbf(), nn = n * n;
    const std::vector<PointCharge> q = nuclei(cofn());
    const std::vector<int> qa(q.size(), -1), atoms = iota(6);
    const Vec out = nuclear_deriv_atoms(b, q, qa, atoms);
    const Vec ip = nuclear_deriv(b, q);  // [3][mu][nu] = d/dA_mu V_mn
    std::vector<int> fatom(n);
    for (std::size_t i = 0; i < b.nshell(); ++i)
      for (int f = 0; f < b.shell(i).nfunc; ++f) fatom[b.shell(i).offset + static_cast<std::size_t>(f)] = b.shell(i).atom;
    double d = 0.0;
    for (std::size_t A = 0; A < 6; ++A)
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu) {
            double r = 0.0;
            if (fatom[mu] == static_cast<int>(A)) r += ip[x * nn + mu * n + nu];
            if (fatom[nu] == static_cast<int>(A)) r += ip[x * nn + nu * n + mu];
            d = std::max(d, std::abs(out[(3 * A + x) * nn + mu * n + nu] - r));
          }
    const double S = maxabs(out);
    std::printf("[deriv_atoms_nuclear] COFNH2/def2-TZVP %s all charges fixed vs nuclear_deriv: %.2e max|out|\n",
                ang == Angular::Spherical ? "sph " : "cart", d / S);
    CHECK(S > 0.0);
    CHECK(d <= 1e-12 * S);
  }
}

TEST_CASE("nuclear_deriv_atoms: bit-identical for 1, 3, 8 threads; subsets, order, repeats") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const std::size_t n = b.nbf(), nn = n * n;
  const std::vector<PointCharge> q = nuclei(benzene());
  const std::vector<int> atoms = iota(12);
  const Vec o1 = nuclear_deriv_atoms(b, q, {}, atoms, threads(1));
  for (int nt : {3, 8}) {
    const Vec on = nuclear_deriv_atoms(b, q, {}, atoms, threads(nt));
    INFO("nuclear_deriv_atoms, " << nt << " threads vs 1");
    CHECK(on.size() == o1.size());
    CHECK(std::memcmp(on.data(), o1.data(), o1.size() * sizeof(double)) == 0);
  }
  CHECK(exactly_symmetric(o1, n));
  // gradient consistency and invariance on a larger case
  const Vec D = random_matrix(n, 99);
  const Vec g = nuclear_gradient(b, q, D);
  double dg = 0.0;
  for (std::size_t m = 0; m < g.size(); ++m) {
    double s = 0.0;
    for (std::size_t e = 0; e < nn; ++e) s += D[e] * o1[m * nn + e];
    dg = std::max(dg, std::abs(s - g[m]));
  }
  const double ti = maxabs(atom_sum(o1, 12, n)), S = maxabs(o1);
  std::printf("[deriv_atoms_nuclear] benzene/def2-TZVP: |D.out - grad| = %.1e max|g|, sum_A out = %.1e max|out|\n",
              dg / maxabs(g), ti / S);
  CHECK(dg <= 1e-12 * maxabs(g));
  CHECK(ti <= 1e-12 * S);
  // subset in any order with repeats and an atom without shells or charges: the same matrices, bit for bit
  const std::vector<int> sub = {7, 2, 40, 2, 0};
  for (int nt : {1, 8}) {
    const Vec os = nuclear_deriv_atoms(b, q, {}, sub, threads(nt));
    REQUIRE(os.size() == sub.size() * 3 * nn);
    for (std::size_t k = 0; k < sub.size(); ++k) {
      const double* got = os.data() + k * 3 * nn;
      if (sub[k] >= 12) {
        CHECK(maxabs(Vec(got, got + 3 * nn)) == 0.0);
        continue;
      }
      CHECK(std::memcmp(got, o1.data() + static_cast<std::size_t>(sub[k]) * 3 * nn, 3 * nn * sizeof(double)) == 0);
    }
  }
}

TEST_CASE("nuclear_deriv_atoms: argument errors and conventions") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf(), nn = n * n;
  const std::vector<PointCharge> q = nuclei(water());
  const std::vector<int> all = {0, 1, 2}, qa_ok = {0, 1, 2}, qa_short = {0, 1}, qa_neg = {0, -2, 1}, bad = {0, -1};
  Vec out(9 * nn, 1.0);
  CHECK_THROWS_AS(nuclear_deriv_atoms(b, q, qa_short, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_deriv_atoms(b, q, qa_neg, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_deriv_atoms(b, q, qa_ok, bad, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(nuclear_deriv_atoms(b, q, qa_ok, all, nullptr), std::invalid_argument);
  std::vector<Shell> s = shells_of(b);
  s[0].atom = -1;
  CHECK_THROWS_AS(nuclear_deriv_atoms(Basis(s, Angular::Spherical), q, qa_ok, all), std::invalid_argument);
  s = synthetic_shells();
  s[0].l = 10;
  CHECK_THROWS_AS(nuclear_deriv_atoms(Basis(s, Angular::Spherical), q, qa_ok, all), std::invalid_argument);
  // empty charge_atom == {0, 1, 2}; empty atoms: nothing written
  nuclear_deriv_atoms(b, q, qa_ok, all, out.data());
  const Vec o = nuclear_deriv_atoms(b, q, {}, all);
  REQUIRE(o.size() == 9 * nn);
  CHECK(std::memcmp(o.data(), out.data(), o.size() * sizeof(double)) == 0);
  CHECK(nuclear_deriv_atoms(b, q, {}, {}).empty());
  nuclear_deriv_atoms(b, q, {}, {}, nullptr);
  // charge atoms beyond every shell atom are allowed (charge 2 on atom 5)
  const std::vector<int> qa_far = {0, 1, 5}, a5 = {5};
  const Vec o5 = nuclear_deriv_atoms(b, q, qa_far, a5);
  CHECK(maxabs(o5) > 0.0);
  // no charges, or only zero charges: zero matrices
  CHECK(maxabs(nuclear_deriv_atoms(b, {}, {}, all)) == 0.0);
  const std::vector<PointCharge> qz = {{0.0, {0, 0, 0}}};
  CHECK(maxabs(nuclear_deriv_atoms(b, qz, {}, all)) == 0.0);
  // one atom with every shell and every charge: everything cancels
  std::vector<Shell> one = shells_of(b);
  for (Shell& x : one) x.atom = 0;
  const std::vector<int> qa_zero = {0, 0, 0}, a0 = {0};
  CHECK(maxabs(nuclear_deriv_atoms(Basis(one, Angular::Spherical), q, qa_zero, a0)) == 0.0);
}

TEST_CASE("timing: nuclear_deriv_atoms vs nuclear_gradient, decane def2-SVP" * doctest::skip()) {
  const auto mol = decane();
  const Basis b = make_basis(mol, load("def2-svp"), Angular::Spherical);
  const std::vector<PointCharge> q = nuclei(mol);
  const int na = static_cast<int>(mol.size());
  const std::vector<int> all = iota(na);
  const std::size_t n = b.nbf();
  const Vec D = random_matrix(n, 5);
  Vec out(3 * static_cast<std::size_t>(na) * n * n), g(3 * static_cast<std::size_t>(na));
  for (const int nt : {1, 8}) {
    auto best = [&](int reps, auto&& f) {
      double t = 1e300;
      for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      return t;
    };
    const ExecOptions o = threads(nt);
    const double tg = best(7, [&] { nuclear_gradient(b, q, D.data(), {}, na, g.data(), o); });
    const double ta = best(7, [&] { nuclear_deriv_atoms(b, q, {}, all, out.data(), o); });
    const double t1 = best(3, [&] {
      for (int A = 0; A < na; ++A) {
        const int one[1] = {A};
        nuclear_deriv_atoms(b, q, {}, one, out.data() + 3 * static_cast<std::size_t>(A) * n * n, o);
      }
    });
    MESSAGE("decane (" << na << " atoms) def2-SVP (" << n << " bf), " << nt << " thread(s): gradient " << tg * 1e3
                       << " ms, deriv_atoms all atoms " << ta * 1e3 << " ms = " << ta / tg << " gradients (output "
                       << out.size() * 8.0 / 1e6 << " MB), one atom per call " << t1 * 1e3 << " ms in total");
  }
}

TEST_CASE("C ABI bite_nuclear_deriv_atoms mirrors the C++ API") {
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
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  const std::vector<int64_t> at64 = {2, 0, 2};
  const std::vector<int> at = {2, 0, 2};
  const std::size_t need = 3 * at.size() * n * n;
  const int64_t nneed = static_cast<int64_t>(need);
  Vec h(need);
  // charge_atom NULL: charge k on atom k
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, at64.data(), 3, h.data(),
                                 nneed, &o) == BITE_OK);
  const Vec ref = nuclear_deriv_atoms(b, q, {}, at, threads(1));
  CHECK(std::memcmp(h.data(), ref.data(), need * sizeof(double)) == 0);
  // explicit charge atoms with a fixed charge (-1)
  const std::vector<int64_t> qa64 = {0, 1, -1};
  const std::vector<int> qa = {0, 1, -1};
  const Vec ref2 = nuclear_deriv_atoms(b, q, qa, at, threads(1));
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), qa64.data(), at64.data(), 3, h.data(),
                                 nneed, &o) == BITE_OK);
  CHECK(std::memcmp(h.data(), ref2.data(), need * sizeof(double)) == 0);
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, at64.data(), 3, h.data(),
                                 nneed - 1, &o) == BITE_ERR_BUFFER_TOO_SMALL);
  const std::vector<int64_t> bad = {0, 3};  // atom outside [0, natom)
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, bad.data(), 2, h.data(),
                                 nneed, &o) != BITE_OK);
  const std::vector<int64_t> badq = {0, 1, 3};  // charge atom outside [-1, natom)
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), badq.data(), at64.data(), 3, h.data(),
                                 nneed, &o) != BITE_OK);
  // shell atoms (NULL shell_atom: a shell on atom 2) must be < natom, as bite_nuclear_gradient
  const std::vector<int64_t> zero1 = {0}, qa0b = {0, 0, 0};
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 2, 3, charge.data(), xyz.data(), qa0b.data(), zero1.data(), 1, h.data(),
                                 nneed, &o) != BITE_OK);
  // empty atom list: nothing to write
  CHECK(bite_nuclear_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, nullptr, 0, nullptr, 0,
                                 nullptr) == BITE_OK);
  // explicit shell and charge atoms: everything on atom 0 of a 2-atom system -> atom 1 gives zero matrices
  std::vector<int64_t> sa(b.nshell(), 0);
  const std::vector<int64_t> qa0 = {0, 0, 0}, one = {1};
  Vec h1(3 * n * n, 1.0);
  CHECK(bite_nuclear_deriv_atoms(hb, sa.data(), 2, 3, charge.data(), xyz.data(), qa0.data(), one.data(), 1, h1.data(),
                                 static_cast<int64_t>(h1.size()), nullptr) == BITE_OK);
  CHECK(maxabs(h1) == 0.0);
  bite_basis_destroy(hb);
}
