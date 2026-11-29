// ECP integrals and their gradient against PySCF 2.15.1 (independent reference; data/pyscf/pyscf_ecp.txt, written by
// tools/pyscf_ecp_ref.py on the cluster on 2026-11-29; PySCF is not needed to run this test).
//
// The file carries geometry (bohr), the orbital shells exactly as PySCF holds them (exponents and coefficients of
// normalised primitives; bite::Normalization::Unit then normalises the contracted function like PySCF does) and the
// ECP numbers; BITE is built from these numbers, never from a library lookup. The stored overlap matrix is compared
// first: it pins down function order, spherical/Cartesian conventions and normalisation. The ECP matrix is
// ECPscalar (ECPscalar_cart for the Cartesian cases), the gradient is the ECP part of PySCF's nuclear gradient for a
// stored seeded random symmetric density, assembled as in pyscf/grad/rhf.py (see the script) and checked there
// against a finite difference of PySCF's own matrix.
//
// ACCURACY OF THE REFERENCE (established with the script, printed there): PySCF's ECPscalar against closed forms is
// 1.4e-14 relative to max|U| (one-centre blocks s..g, real I ECP, 50 functions) and 2.1e-14 (purely local ECP,
// off-centre s functions); its gradient assembly against a 4-point finite difference of its own matrix is
// <= 1.4e-10 absolute (relative to max|g| <= 1.1e-11). So PySCF is good to about 1e-13 relative; the tolerances
// below (kTolU, kTolG, relative to the largest element of the matrix / gradient) are set from the deviation
// actually observed between the two codes and are NOT to be loosened to make a case pass.
// The test compares no wall times.
#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/golden_io.hpp"
#include "bite/drivers.hpp"
#include "bite/ecp.hpp"

using namespace bite;

namespace {

// Tolerances, relative to the largest |element| of the matrix / gradient. Set from the deviations observed between
// the codes (matrix <= 2.3e-14, gradient <= 1.5e-13 for every case but Au, then a margin of a factor 3 or more), not to
// be loosened to make a case pass.
// Au (ECP60): the full comparison deviates by 5.9e-13 (matrix) and 2.3e-10 .. 7.4e-10 (gradient, depending on the
// density; up to 6.5e-9 absolute), and the cause is on the PySCF side: PySCF returns EXACTLY 0 for three shell-pair
// blocks (H f/g with Cl s/p, ~1e-10 apart, 6.8 bohr from Au) whose true size is 1.4e-10, 1.1e-10, 5.6e-11 in the
// matrix and up to 1e-9 in the gradient. BITE's value, its analytic derivative, a 4-point difference of BITE's matrix
// and a 4-point difference of the brute-force quadrature oracle (tests/properties/test_ecp.cpp) agree for these blocks
// to 7 digits (diagnostic, not part of the suite). So the full Au comparison keeps the loose tolerance below (documented
// PySCF truncation) and everything else is compared tightly with those blocks left out ("masked" density and matrix).
struct Tol {
  double U, g;
};
Tol tolerance(const std::string& name) {
  if (name == "AuHCl_ecp60") return {2.5e-12, 3e-9};  // full comparison, PySCF screening, see above
  return {1e-13, 2e-12};
}
constexpr double kTolS = 1e-12;
constexpr double kTolExact = 1e-12;

using DVec = std::vector<double>;

struct Variant {  // one angular type of a case
  bool present = false;
  int nbf = 0;
  DVec S, U, D, g, E, gm;  // triangles (S, U, D, E), g and gm: natom * 3
};
struct Case {
  std::string name;
  std::vector<std::array<double, 3>> pos;
  std::vector<Shell> shells;
  std::vector<EcpCenter> ecps;
  Variant sph, cart;
  std::vector<std::pair<int, int>> mask;  // shell-pair blocks PySCF returns as exactly 0 (see run_variant)
};

std::vector<Case> read_cases() {
  const auto path = bite::testing::golden::source_dir() / "data" / "pyscf" / "pyscf_ecp.txt";
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  std::vector<Case> cases;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    std::string key;
    is >> key;
    if (key == "case") {
      cases.emplace_back();
      is >> cases.back().name;
      continue;
    }
    if (key == "end") continue;
    if (key == "mask") {
      int I = 0, J = 0;
      is >> I >> J;
      cases.back().mask.emplace_back(I, J);
      continue;
    }
    REQUIRE(!cases.empty());
    Case& c = cases.back();
    auto vec = [&](DVec& v) {
      double x;
      while (is >> x) v.push_back(x);
    };
    if (key == "atom") {
      std::string sym;
      std::array<double, 3> p{};
      is >> sym >> p[0] >> p[1] >> p[2];
      c.pos.push_back(p);
    } else if (key == "shell") {
      Shell s;
      int nprim = 0;
      is >> s.atom >> s.l >> nprim >> s.ncontr;
      s.center = c.pos.at(static_cast<std::size_t>(s.atom));
      std::getline(in, line);  // exps
      {
        std::istringstream l2(line);
        std::string k;
        l2 >> k;
        double x;
        while (l2 >> x) s.exponents.push_back(x);
      }
      for (int k = 0; k < s.ncontr; ++k) {
        std::getline(in, line);
        std::istringstream l2(line);
        std::string kk;
        l2 >> kk;
        double x;
        while (l2 >> x) s.coefficients.push_back(x);
      }
      REQUIRE(static_cast<int>(s.exponents.size()) == nprim);
      REQUIRE(s.coefficients.size() == static_cast<std::size_t>(nprim * s.ncontr));
      c.shells.push_back(std::move(s));
    } else if (key == "ecp") {
      EcpCenter e;
      is >> e.atom >> e.potential.lmax >> e.potential.ncore;
      e.position = c.pos.at(static_cast<std::size_t>(e.atom));
      e.potential.semilocal.resize(static_cast<std::size_t>(e.potential.lmax));
      c.ecps.push_back(std::move(e));
    } else if (key == "local" || key == "semi") {
      EcpCenter& e = c.ecps.back();
      int l = -1, n = 0;
      if (key == "semi") is >> l;
      is >> n;
      std::vector<EcpTerm> t(static_cast<std::size_t>(n));
      for (EcpTerm& x : t) is >> x.power >> x.exponent >> x.coefficient;
      if (key == "local") e.potential.local = std::move(t);
      else e.potential.semilocal.at(static_cast<std::size_t>(l)) = std::move(t);
    } else {
      const std::size_t us = key.find('_');
      REQUIRE(us != std::string::npos);
      const std::string what = key.substr(0, us), tag = key.substr(us + 1);
      if (what == "nbf") {
        (tag == "sph" ? c.sph : c.cart).present = true;
        is >> (tag == "sph" ? c.sph : c.cart).nbf;
        continue;
      }
      Variant& v = tag == "sph" ? c.sph : c.cart;
      if (what == "S") vec(v.S);
      else if (what == "U") vec(v.U);
      else if (what == "D") vec(v.D);
      else if (what == "g") vec(v.g);
      else if (what == "E") vec(v.E);
      else if (what == "gm") vec(v.gm);
    }
  }
  return cases;
}

DVec full_sym(const DVec& t, std::size_t n) {
  DVec M(n * n);
  std::size_t k = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) M[i * n + j] = M[j * n + i] = t[k++];
  return M;
}
double maxabs(const DVec& v) {
  double m = 0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}
double maxdiff(const DVec& a, const DVec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

// BITE orders the spherical components m = -l..l (p: y, z, x); PySCF / libcint uses x, y, z for p (all other l agree;
// Cartesian orders agree). perm[i] = BITE index of PySCF function i; matrices are compared in PySCF order.
std::vector<std::size_t> pyscf_order(const Basis& b) {
  std::vector<std::size_t> perm(b.nbf());
  for (std::size_t i = 0; i < perm.size(); ++i) perm[i] = i;
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const ShellView sv = b.shell(s);
    if (sv.l != 1 || b.angular() != Angular::Spherical) continue;
    for (int k = 0; k < sv.ncontr; ++k) {
      const std::size_t o = sv.offset + static_cast<std::size_t>(k) * 3;
      perm[o] = o + 2, perm[o + 1] = o, perm[o + 2] = o + 1;
    }
  }
  return perm;
}

void run_variant(const Case& c, const Variant& v, Angular ang, const char* tag) {
  const Basis basis(c.shells, ang, Normalization::Unit);
  const std::size_t n = basis.nbf();
  REQUIRE(static_cast<int>(n) == v.nbf);
  const std::vector<std::size_t> perm = pyscf_order(basis);
  // Cartesian normalisation: libcint/PySCF give every Cartesian component of l >= 2 the radial normalisation of the
  // spherical shell (p and s carry the Y_1m / Y_00 factors, so they equal BITE's); BITE normalises x^l (basis.hpp).
  // PySCF function = sc * BITE function with sc = sqrt(4 pi / (2l+1)) for l >= 2 (derived; the overlap check below
  // confirms it to 1e-15). Matrices move to PySCF normalisation as M_ref = sc_i sc_j M_bite, the density the other way.
  std::vector<double> sc(n, 1.0);
  if (ang == Angular::Cartesian)
    for (std::size_t s = 0; s < basis.nshell(); ++s) {
      const ShellView sv = basis.shell(s);
      if (sv.l >= 2)
        for (int f = 0; f < sv.nfunc; ++f) sc[sv.offset + static_cast<std::size_t>(f)] = std::sqrt(4.0 * 3.14159265358979323846 / (2 * sv.l + 1));
    }
  const DVec Dref = full_sym(v.D, n);
  DVec D(n * n);  // the density in BITE order
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[perm[i] * n + perm[j]] = Dref[i * n + j] * sc[perm[i]] * sc[perm[j]];
  auto tri_ref = [&](const DVec& M) {  // upper triangle in PySCF order
    DVec t;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i; j < n; ++j) t.push_back(M[perm[i] * n + perm[j]] * sc[perm[i]] * sc[perm[j]]);
    return t;
  };
  const Tol tol = tolerance(c.name);
  ExecOptions o1, o4;
  o1.nthreads = 1;
  o4.nthreads = 4;

  const DVec S = overlap(basis, o1);
  const double dS = maxdiff(tri_ref(S), v.S);
  auto now = [] { return std::chrono::steady_clock::now(); };
  const auto t0 = now();
  const DVec U1 = ecp(basis, c.ecps, o1);
  const auto t1 = now();
  const DVec U4 = ecp(basis, c.ecps, o4);
  const auto t2 = now();
  // the 1-thread gradient is the slow part: run it (and the bit-identity check against 4 threads) on the smaller cases
  const DVec G4 = ecp_gradient(basis, c.ecps, D, o4);
  const auto t3 = now();
  const DVec G1 = n <= 52 ? ecp_gradient(basis, c.ecps, D, o1) : G4;
  const auto t4 = now();
  auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  std::printf("    (info) seconds: U 1 thread %.2f, U 4 threads %.2f, g 4 threads %.2f, g 1 thread %.2f\n", sec(t0, t1),
              sec(t1, t2), sec(t2, t3), sec(t3, t4));
  const double sU = maxabs(v.U), sG = maxabs(v.g);
  const double dU = maxdiff(tri_ref(U1), v.U) / sU;
  REQUIRE(G1.size() == v.g.size());
  const double dG = maxdiff(G1, v.g) / (sG > 0 ? sG : 1.0);  // one-centre case: gradient is exactly 0, absolute check
  std::printf("  pyscf-ecp %-20s %-4s nbf=%3zu  |S|dev=%.2e  U rel dev=%.2e (max|U|=%.4g)  g rel dev=%.2e (max|g|=%.4g)\n",
              c.name.c_str(), tag, n, dS, dU, sU, dG, sG);
  CHECK_MESSAGE(dS < kTolS, c.name << " " << tag << ": overlap differs by " << dS);
  CHECK_MESSAGE(dU < tol.U, c.name << " " << tag << ": ECP matrix, relative deviation " << dU);
  CHECK_MESSAGE(dG < tol.g, c.name << " " << tag << ": ECP gradient, relative deviation " << dG);
  CHECK(U1 == U4);  // bit-identical for every thread count
  CHECK(G1 == G4);
  if (!c.mask.empty() && ang == Angular::Spherical) {
    // everything except the blocks PySCF drops: matrix elements outside them, gradient for a density without them
    std::vector<int> shell_of(n);
    for (std::size_t sh = 0; sh < basis.nshell(); ++sh)
      for (int f = 0; f < basis.shell(sh).nfunc; ++f) shell_of[basis.shell(sh).offset + static_cast<std::size_t>(f)] = static_cast<int>(sh);
    auto masked = [&](int a, int b) {
      for (auto [I, J] : c.mask)
        if ((a == I && b == J) || (a == J && b == I)) return true;
      return false;
    };
    const DVec Ut = tri_ref(U1);
    double dm = 0, blockB = 1e300, blockR = 0;
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i; j < n; ++j, ++k)
        if (masked(shell_of[i], shell_of[j])) blockR = std::max(blockR, std::abs(v.U[k]));
        else dm = std::max(dm, std::abs(Ut[k] - v.U[k]));
    DVec Dm = D;
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b)
        if (masked(shell_of[perm[a]], shell_of[perm[b]])) Dm[perm[a] * n + perm[b]] = 0.0;
    const DVec Gm = ecp_gradient(basis, c.ecps, Dm, o4);
    const double dGm = maxdiff(Gm, v.gm) / maxabs(v.gm), dUm = dm / sU;
    // size of BITE's own largest element in the dropped blocks
    double bmax = 0;
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b)
        if (masked(shell_of[perm[a]], shell_of[perm[b]])) bmax = std::max(bmax, std::abs(U1[perm[a] * n + perm[b]]));
    (void)blockB;
    std::printf("    masked: matrix rel dev %.2e, gradient rel dev %.2e; dropped blocks: PySCF max|U| %.1e, BITE %.1e\n", dUm, dGm, blockR, bmax);
    CHECK_MESSAGE(dUm < 1e-13, c.name << ": matrix outside the PySCF-dropped blocks, relative deviation " << dUm);
    CHECK_MESSAGE(dGm < 1e-10, c.name << ": gradient without the PySCF-dropped blocks, relative deviation " << dGm);
    CHECK(blockR == 0.0);  // PySCF: exactly zero
    CHECK(bmax > 1e-11);   // BITE (and the oracle): about 1e-10
  }
  if (!v.E.empty()) {
    const double dE = maxdiff(tri_ref(U1), v.E) / maxabs(v.E);
    std::printf("    closed form vs BITE: rel dev %.2e;  vs PySCF: %.2e\n", dE, maxdiff(v.U, v.E) / maxabs(v.E));
    CHECK_MESSAGE(dE < kTolExact, c.name << ": BITE vs closed form " << dE);
  }
}

}  // namespace

TEST_CASE("golden: ECP matrix and gradient against PySCF") {
  const std::vector<Case> cases = read_cases();
  CHECK(cases.size() >= 6);
  for (const Case& c : cases) {
    CAPTURE(c.name);
    REQUIRE(c.sph.present);
    run_variant(c, c.sph, Angular::Spherical, "sph");
    if (c.cart.present) run_variant(c, c.cart, Angular::Cartesian, "cart");
  }
}
