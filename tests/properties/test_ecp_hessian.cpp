// ecp_hessian and ecp_deriv_atoms (bite/ecp.hpp, BITE #17 pieces S6-6 and S6-7b), no external ECP code:
//  * ecp_hessian against a 5-point central difference (h = 1e-3 bohr) of ecp_gradient (screening off) in every atom
//    coordinate (shells AND ECP centres of the atom move), criterion max|H - H_FD| <= 1e-9 max|H|;
//  * ecp_deriv_atoms against a 5-point central difference of ecp() (screening off), the same criterion;
//  * systems (default run, two atoms each): HI/def2-SVP + def2 ECP28MWB (I) sph, AuH/def2-SVP + def2 ECP60MWB (Au)
//    cart (functions on and off the ECP centres), synthetic generally contracted shells s-g with made-up potentials
//    (powers 0, 1, 2 in the local part: numerical path, on the atom of its functions; Gaussian local part with
//    projectors up to g, on an atom but displaced from its functions: fused path) sph, and the same plus a fixed
//    centre (atom -1) at a function centre cart. Skipped "long:" cases (--no-skip): CH3I, AuClH and a four-atom
//    synthetic set with a centre on a shell-less atom, each sph and cart;
//  * sum_mn D_mn ecp_deriv_atoms[A x] = ecp_gradient (screening off, non-symmetric D) to 1e-12 max|g|;
//  * exact symmetry; translational invariance (rows of H, sum over atoms of the derivative matrices) <= 1e-12 max
//    whenever every centre is on an atom; H(D) = H((D + D^T)/2); bit-identical for 1, 3 and 8 threads; atom subsets,
//    order and repeats of ecp_deriv_atoms; argument errors; C ABI bite_ecp_hessian / bite_ecp_deriv_atoms;
//  * p52 case B884 (tight d, exponent 2e6, 1.8 bohr from an ECP centre; properties.test_ecp, I54): sum_mn D_mn
//    ecp_deriv_atoms against the fixed 32768-point reference gradient, ecp_hessian against a 5-point FD (h = 1e-4).
// libcint reference (design: ECPscalar_ipipnuc, ECPscalar_ipnucip): not available. Those integrals belong to PySCF's
// libnp ECP code, not to libcint; the libcint fork used by config A (tools/libcint at bffd551) has no ECP integrals.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
using P3 = std::array<double, 3>;
constexpr double kPiE = 3.14159265358979323846;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

Vec random_matrix(std::size_t n, unsigned seed) {  // not symmetric
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

ExecOptions opts(int nt) {
  ExecOptions o;
  o.nthreads = nt;
  o.screening = Screening::off();
  return o;
}

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

Shell shell(int l, P3 c, std::vector<double> e, std::vector<double> d, int ncontr, int atom) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = std::move(e);
  s.coefficients = std::move(d);
  s.ncontr = ncontr;
  s.atom = atom;
  return s;
}

EcpCenter center(P3 pos, int atom, int lmax, std::vector<EcpTerm> local, std::vector<std::vector<EcpTerm>> semi) {
  EcpCenter c;
  c.position = pos;
  c.atom = atom;
  c.potential.lmax = lmax;
  c.potential.local = std::move(local);
  c.potential.semilocal = std::move(semi);
  return c;
}

// powers 0, 1 and 2 in every part: the local part goes through the numerical branch
EcpCenter mixed_center(P3 pos, int atom, int lmax) {
  std::vector<std::vector<EcpTerm>> semi;
  for (int l = 0; l < lmax; ++l)
    semi.push_back({{l % 3, 1.3 + 0.7 * l, 4.0 - 1.5 * l}, {2, 0.8 + 0.3 * l, 1.2 + 0.4 * l}, {(l + 1) % 3, 2.6, -0.9}});
  return center(pos, atom, lmax, {{1, 1.7, -2.4}, {0, 3.1, 0.8}, {2, 0.9, -0.6}}, semi);
}

// power-2 terms only (def2 type): Gaussian local part, the fused one-pass kernel
EcpCenter gauss_center(P3 pos, int atom, int lmax) {
  std::vector<std::vector<EcpTerm>> semi;
  for (int l = 0; l < lmax; ++l) semi.push_back({{2, 1.5 + 0.4 * l, 6.0 - 1.0 * l}, {2, 0.6 + 0.2 * l, 0.8}});
  return center(pos, atom, lmax, {{2, 1.1, -3.0}}, semi);
}

std::string root() { return BITE_SOURCE_DIR; }

// def2-SVP for H..Kr from data/basis, I / Rb / Au and their def2 ECPs from tests/unit/data
struct Def2 {
  BasisSet basis;
  EcpSet ecps;
  Def2() {
    basis = load_gaussian94(root() + "/data/basis/def2-svp.gbs");
    const std::string irb = root() + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs", au = root() + "/tests/unit/data/def2_svp_ecp_Au.gbs";
    const BasisSet heavy = load_gaussian94(irb);
    for (int z : heavy.elements()) {
      const auto s = heavy.shells(z);
      basis.set_element(z, std::vector<ElementShell>(s.begin(), s.end()));
    }
    ecps = load_gaussian94_ecp(irb);
    const BasisSet aus = load_gaussian94(au);
    const auto s = aus.shells(79);
    basis.set_element(79, std::vector<ElementShell>(s.begin(), s.end()));
    ecps.set_element(79, load_gaussian94_ecp(au).potential(79));
  }
};
const Def2& def2() {
  static const Def2 d;
  return d;
}

std::vector<Atom> ch3i() {  // C-I 2.14 A, C-H 1.09 A, H-C-I 108 degrees, slightly distorted
  using bite::testing::detail::atom_ang;
  std::vector<Atom> m = {atom_ang(6, 0.0, 0.0, 0.0), atom_ang(53, 0.02, -0.03, 2.14)};
  for (int k = 0; k < 3; ++k) {
    const double th = (108.0 + 2.0 * k) * kPiE / 180.0, ph = 2.0 * kPiE * k / 3.0 + 0.1;
    m.push_back(atom_ang(1, 1.09 * std::sin(th) * std::cos(ph), 1.09 * std::sin(th) * std::sin(ph), 1.09 * std::cos(th)));
  }
  return m;
}
std::vector<Atom> auclh() {  // bent H-Au-Cl: Au-Cl 2.28 A, Au-H 1.53 A
  using bite::testing::detail::atom_ang;
  return {atom_ang(79, 0.0, 0.0, 0.0), atom_ang(17, 0.1, 0.05, -2.28), atom_ang(1, 0.35, -0.12, 1.49)};
}
std::vector<Atom> hi() {  // H-I 1.61 A, skewed
  using bite::testing::detail::atom_ang;
  return {atom_ang(53, 0.0, 0.0, 0.0), atom_ang(1, 0.3, 0.5, 1.45)};
}

// synthetic shells s..g on atoms 0..2 (general contractions, one tight s)
const P3 kP[4] = {{0.0, 0.0, 0.0}, {1.9, 0.4, -0.3}, {-0.6, 1.7, 0.9}, {1.1, -1.3, 1.4}};
std::vector<Shell> synthetic_shells() {
  return {shell(0, kP[0], {40.0, 2.0, 0.35}, {0.2, 0.6, 0.4, 0.1, -0.5, 0.9}, 2, 0),
          shell(1, kP[0], {1.4, 0.3}, {0.6, 0.5}, 1, 0),
          shell(2, kP[0], {0.9}, {1.0}, 1, 0),
          shell(3, kP[1], {1.6, 0.45}, {0.7, 0.4}, 1, 1),
          shell(0, kP[1], {0.8}, {1.0}, 1, 1),
          shell(4, kP[1], {1.2}, {1.0}, 1, 1),
          shell(2, kP[2], {2.2, 0.5}, {0.6, 0.5, -0.3, 1.0}, 2, 2),
          shell(4, kP[2], {0.7}, {1.0}, 1, 2),
          shell(1, kP[2], {0.6}, {1.0}, 1, 2)};
}

struct Case {
  std::string name;
  std::vector<Shell> shells;
  Angular ang;
  std::vector<EcpCenter> centers;
  int natom;
  bool invariant;
};

std::vector<Case> cases() {
  const Def2& d = def2();
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"CH3I/def2-SVP+ECP" + tag, shells_of(make_basis(ch3i(), d.basis, ang)), ang, make_ecp(ch3i(), d.ecps), 5,
                 true});
    c.push_back({"AuClH/def2-SVP+ECP" + tag, shells_of(make_basis(auclh(), d.basis, ang)), ang, make_ecp(auclh(), d.ecps),
                 3, true});
    // ECP centres: numerical local part on atom 0 (its functions sit on it), Gaussian ones on the shell-less atom 3
    // and on atom 1 but 0.3 bohr away from atom 1's functions (projectors up to g)
    const P3 off1 = {kP[1][0] + 0.2, kP[1][1] - 0.2, kP[1][2] + 0.1};
    std::vector<EcpCenter> cs = {mixed_center(kP[0], 0, 3), gauss_center(kP[3], 3, 2), gauss_center(off1, 1, 5)};
    c.push_back({"synthetic s-g, 3 ECP centres" + tag, synthetic_shells(), ang, cs, 4, true});
    // plus a fixed centre (atom -1) at the functions of atom 2: not invariant
    cs.push_back(mixed_center(kP[2], -1, 2));
    c.push_back({"synthetic s-g, + fixed centre" + tag, synthetic_shells(), ang, cs, 4, false});
  }
  return c;
}

std::vector<Atom> auh() {  // Au-H 1.53 A, skewed
  using bite::testing::detail::atom_ang;
  return {atom_ang(79, 0.0, 0.0, 0.0), atom_ang(1, 0.35, -0.12, 1.49)};
}

// Two-atom cases of the default run (the full set above: skipped "long:" test cases). Synthetic: s-g on two atoms, a
// numerical-local centre on atom 0 (its functions on it), a Gaussian one with projectors up to g on atom 1 but 0.3 bohr
// from its functions (fused kernel); in the cartesian case also a fixed centre at the functions of atom 1.
std::vector<Case> quick_cases() {
  const Def2& d = def2();
  std::vector<Case> c;
  c.push_back({"HI/def2-SVP+ECP sph", shells_of(make_basis(hi(), d.basis, Angular::Spherical)), Angular::Spherical,
               make_ecp(hi(), d.ecps), 2, true});
  c.push_back({"AuH/def2-SVP+ECP cart", shells_of(make_basis(auh(), d.basis, Angular::Cartesian)), Angular::Cartesian,
               make_ecp(auh(), d.ecps), 2, true});
  const std::vector<Shell> s = {shell(0, kP[0], {40.0, 2.0, 0.35}, {0.2, 0.6, 0.4, 0.1, -0.5, 0.9}, 2, 0),
                                shell(3, kP[0], {1.1}, {1.0}, 1, 0), shell(1, kP[1], {0.9}, {1.0}, 1, 1),
                                shell(2, kP[1], {1.4, 0.4}, {0.6, 0.5}, 1, 1), shell(4, kP[1], {1.2}, {1.0}, 1, 1)};
  const P3 off1 = {kP[1][0] + 0.2, kP[1][1] - 0.2, kP[1][2] + 0.1};
  std::vector<EcpCenter> cs = {mixed_center(kP[0], 0, 2), gauss_center(off1, 1, 5)};
  c.push_back({"synthetic s-g, 2 ECP centres sph", s, Angular::Spherical, cs, 2, true});
  cs.push_back(mixed_center(kP[1], -1, 2));
  c.push_back({"synthetic s-g, + fixed centre cart", s, Angular::Cartesian, cs, 2, false});
  return c;
}

Basis displaced(const Case& c, int A, int x, double st, std::vector<EcpCenter>& cs) {
  std::vector<Shell> s = c.shells;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  cs = c.centers;
  for (EcpCenter& e : cs)
    if (e.atom == A) e.position[static_cast<std::size_t>(x)] += st;
  return Basis(s, c.ang);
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
  const double rel = translation_residual(H, natom) / std::max(maxabs(H), 1e-300);
  INFO(label << ": max |sum_B H[A x][B y]| = " << rel << " of max|H|");
  CHECK(rel <= 1e-12);
  return rel;
}

std::vector<int> iota(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) v[static_cast<std::size_t>(k)] = k;
  return v;
}

}  // namespace

namespace {

void hessian_fd(const std::vector<Case>& list) {
  constexpr double h = 1e-3, tol = 1e-9;
  unsigned seed = 700;
  for (const Case& c : list) {
    const Basis b(c.shells, c.ang);
    const Vec D = random_matrix(b.nbf(), ++seed);
    Vec H(9 * static_cast<std::size_t>(c.natom) * static_cast<std::size_t>(c.natom));
    ecp_hessian(b, c.centers, D.data(), c.natom, H.data(), opts(8));
    const Vec F = fd_hessian(c.natom, h, [&](int A, int x, double st) {
      std::vector<EcpCenter> cs;
      const Basis m = displaced(c, A, x, st, cs);
      Vec g(3 * static_cast<std::size_t>(c.natom));
      ecp_gradient(m, cs, D.data(), c.natom, g.data(), opts(8));
      return g;
    });
    const double d = max_abs_diff(H, F), S = maxabs(H);
    const std::string label = c.name + " N=" + std::to_string(b.nbf());
    const double inv = check_structure(label, H, c.natom, c.invariant);
    char rs[32] = "n/a (fixed centre)";
    if (inv >= 0.0) std::snprintf(rs, sizeof rs, "%.1e max|H|", inv);
    std::printf("[ecp_hessian] %-44s max|H-FD| = %.2e = %.2e max|H| (max|H| %.3e), row sums %s\n", label.c_str(), d,
                d / S, S, rs);
    INFO(label << ": max|H - FD| = " << d << ", max|H| = " << S);
    CHECK(S > 0.0);
    CHECK(d <= tol * S);
  }
}

void deriv_atoms_fd(const std::vector<Case>& list) {
  constexpr double h = 1e-3, tol = 1e-9;
  unsigned seed = 900;
  for (const Case& c : list) {
    const Basis b(c.shells, c.ang);
    const std::size_t n = b.nbf(), nn = n * n;
    const std::vector<int> all = iota(c.natom);
    const Vec X = ecp_deriv_atoms(b, c.centers, all, opts(8));
    REQUIRE(X.size() == 3 * all.size() * nn);
    // finite differences of the matrix
    Vec F(X.size(), 0.0);
    const double step[4] = {-2 * h, -h, h, 2 * h}, wt[4] = {1.0, -8.0, 8.0, -1.0};
    for (int A = 0; A < c.natom; ++A)
      for (int x = 0; x < 3; ++x) {
        double* f = F.data() + (3 * static_cast<std::size_t>(A) + static_cast<std::size_t>(x)) * nn;
        for (int s = 0; s < 4; ++s) {
          std::vector<EcpCenter> cs;
          // two statements: displaced() fills cs, and the order of evaluation of function arguments is unspecified
          // (GCC built the span of the still empty cs first, so the FD side ran without ECP centres)
          const Basis m = displaced(c, A, x, step[s], cs);
          const Vec U = ecp(m, cs, opts(8));
          for (std::size_t e = 0; e < nn; ++e) f[e] += wt[s] * U[e];
        }
        for (std::size_t e = 0; e < nn; ++e) f[e] /= 12.0 * h;
      }
    const double d = max_abs_diff(X, F), S = maxabs(X);
    // symmetry in mu, nu
    bool sym = true;
    for (std::size_t k = 0; k < 3 * all.size(); ++k)
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j)
          if (std::memcmp(&X[k * nn + i * n + j], &X[k * nn + j * n + i], sizeof(double)) != 0) sym = false;
    // sum D out = ecp_gradient (non-symmetric D)
    const Vec D = random_matrix(n, ++seed);
    Vec g(3 * static_cast<std::size_t>(c.natom));
    ecp_gradient(b, c.centers, D.data(), c.natom, g.data(), opts(1));
    double dg = 0.0;
    for (std::size_t k = 0; k < g.size(); ++k) {
      double s = 0.0;
      for (std::size_t e = 0; e < nn; ++e) s += D[e] * X[k * nn + e];
      dg = std::max(dg, std::abs(s - g[k]));
    }
    // translational invariance: sum over atoms
    double inv = 0.0;
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t e = 0; e < nn; ++e) {
        double s = 0.0;
        for (int A = 0; A < c.natom; ++A) s += X[(3 * static_cast<std::size_t>(A) + x) * nn + e];
        inv = std::max(inv, std::abs(s));
      }
    const std::string label = c.name + " N=" + std::to_string(n);
    std::printf("[ecp_deriv_atoms] %-40s max|X-FD| = %.2e = %.2e max|X|, sum D X - g = %.2e max|g|, sum_A X = %.1e max|X|%s\n",
                label.c_str(), d, d / S, dg / maxabs(g), inv / S, c.invariant ? "" : " (fixed centre)");
    INFO(label);
    CHECK(sym);
    CHECK(S > 0.0);
    CHECK(d <= tol * S);
    CHECK(dg <= 1e-12 * maxabs(g));
    if (c.invariant) CHECK(inv <= 1e-12 * S);
  }
}

}  // namespace

TEST_CASE("ecp_hessian vs 5-point FD of ecp_gradient (h = 1e-3), symmetry, row sums") { hessian_fd(quick_cases()); }

TEST_CASE("ecp_deriv_atoms vs 5-point FD of ecp() (h = 1e-3), gradient, invariance") { deriv_atoms_fd(quick_cases()); }

// I54 case B884 of the random p52 family B (properties.test_ecp "no chance agreement of noisy radial rules"): two
// ECP centres with up to seven mixed-sign terms per channel, a tight d (exponent 2e6) 1.8 bohr from the first. The
// radial node offsets of the second-derivative kernel (cart_block_hess) are formed without cancellation like those
// of ecp() / ecp_gradient (ecp_kernel.cpp, Node). sum_mn D_mn ecp_deriv_atoms against the reference gradient of
// test_ecp (fixed 32768-point radial rules) to 2e-11 of max|g|, as ecp_gradient there. ecp_hessian: exact symmetry,
// row sums, and a 5-point FD of ecp_gradient with h = 1e-4 (the d function has a width of 5e-4 bohr: truncation and
// the 1e-9 noise of the gradient limit the FD to a few 1e-6 of max|H|, measured 6.2e-6 on AKL007, 2026-12-12).
TEST_CASE("ecp_hessian / ecp_deriv_atoms: tight d near an ECP centre (I54, p52 case B884)") {
  std::vector<EcpCenter> c(2);
  c[0].position = {0.0, 0.0, 0.0};
  c[0].atom = 0;
  c[0].potential.lmax = 4;
  c[0].potential.local = {{1, 37.803825026134085, 13.999334751321577}, {2, 0.87020900954612712, 5.3329616835744034},
                          {1, 110.22743646626309, 45.588305293541879}, {2, 0.22942772153927268, 8.9773369441489805},
                          {2, 44.114485012321069, 36.53764706680073}, {2, 2.1668776014812567, -6.4937329614151587}};
  c[0].potential.semilocal = {
      {{2, 0.087036508971295376, 58.160800610132071}, {2, 21.907261262500942, -10.368741323950601},
       {2, 9.0072293978221989, 54.312064886347216}, {1, 103.38471462682463, 14.733469720715114},
       {1, 0.42941492584647262, -16.995820560604777}, {1, 14.078612363534427, 57.753650307419036},
       {0, 5.2898716357475797, 34.053275167041008}},
      {{2, 3.2527234239004694, 44.435950744968366}, {0, 217.77655146705166, 57.429952356639774},
       {1, 0.46822861414313088, 26.347716943278421}},
      {{1, 284.10137930427379, -9.0828427737123896}, {2, 384.39741228550139, 12.793815174288063},
       {2, 3.7985647682524504, 59.460531282492354}, {0, 1045.2420201373038, 43.767981473464886}},
      {{0, 99.682692833661818, -27.847713885157642}, {2, 9.3852196592943837, 48.777758745681226},
       {1, 1332.9493017657633, 29.880062258175776}, {2, 1.6429608358829186, -26.070493962878853},
       {0, 1.5680718429641751, 49.429709047120397}, {2, 1.827555546380041, 17.454685680980276},
       {1, 1281.2527744354461, 50.754938592157828}}};
  c[1].position = {-1.3886282395027341, 1.6437855466419107, 9.5361942583471251};
  c[1].atom = 1;
  c[1].potential.lmax = 1;
  c[1].potential.local = {{2, 267.95745739775231, -9.3488352296327015}, {0, 118.38136566020268, -25.549973494795712},
                          {2, 1715.0433216828769, 33.716904778700624}};
  c[1].potential.semilocal = {{{2, 1201.4550554008249, -24.280976076248454}, {1, 1.6355037326620019, 12.775423325411815}}};
  const std::vector<Shell> sh = {
      shell(2, {-0.31481701276951962, -1.7616490268486207, -0.16299881622228987}, {2083450.3699738076},
            {0.96002322898901293}, 1, 2),
      shell(0, {2.6194668145208162, -3.5231687309166198, 12.441039591378544}, {415508.58073339198},
            {0.27916375202808541}, 1, 3),
      shell(0, {0.0, 0.0, 0.0}, {0.8463968930337975}, {0.39899627193262854}, 1, 4)};
  const Case cs{"B884", sh, Angular::Spherical, c, 5, true};
  const Basis b(sh, Angular::Spherical);
  const std::size_t n = b.nbf(), nn = n * n;
  REQUIRE(n == 7);
  Vec D(nn);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(1 + i + j);
  const double gref[15] = {-1.4048771883467801,     -7.8613939876691337,    -0.72738586389832049,
                           0, 0, 0,
                           1.404877188311251,       7.8613939876372125,     0.7273858638676246,
                           -4.6872917274806325e-15, 6.3043820808912832e-15, -2.2262080830615495e-14,
                           3.5533880787132634e-11,  3.1915045699947788e-11, 3.0718236051365003e-11};
  const Vec X = ecp_deriv_atoms(b, c, iota(5), opts(8));
  REQUIRE(X.size() == 15 * nn);
  double eg = 0.0;
  for (std::size_t k = 0; k < 15; ++k) {
    double s = 0.0;
    for (std::size_t e = 0; e < nn; ++e) s += D[e] * X[k * nn + e];
    eg = std::max(eg, std::abs(s - gref[k]));
  }
  Vec H(225);
  ecp_hessian(b, c, D.data(), 5, H.data(), opts(8));
  check_structure("B884", H, 5, true);
  const Vec F = fd_hessian(5, 1e-4, [&](int A, int x, double st) {
    std::vector<EcpCenter> moved;
    const Basis m = displaced(cs, A, x, st, moved);
    Vec g(15);
    ecp_gradient(m, moved, D.data(), 5, g.data(), opts(8));
    return g;
  });
  const double dh = max_abs_diff(H, F), S = maxabs(H);
  MESSAGE("B884: max|sum D X - g_ref| " << eg << " = " << eg / 7.8613939876691337 << " max|g|; max|H - FD| " << dh
                                        << " = " << dh / S << " max|H| (max|H| " << S << ")");
  CHECK(eg <= 2e-11 * 7.8613939876691337);
  CHECK(S > 0.0);
  CHECK(dh <= 3e-5 * S);
}

// The larger systems (CH3I, AuClH, synthetic s-g with three centres on four atoms, sph and cart): about 4 min with 8
// threads, 11 min without OpenMP; run with --no-skip.
TEST_CASE("long: ecp_hessian vs FD, CH3I / AuClH / synthetic, sph and cart" * doctest::skip()) { hessian_fd(cases()); }

TEST_CASE("long: ecp_deriv_atoms vs FD, CH3I / AuClH / synthetic, sph and cart" * doctest::skip()) {
  deriv_atoms_fd(cases());
}

TEST_CASE("ecp_hessian / ecp_deriv_atoms: bit-identical for 1, 3, 8 threads; weights; subsets, order, repeats") {
  const Def2& d = def2();
  for (const auto& mol : {hi(), auh()}) {
    const Basis b = make_basis(mol, d.basis, Angular::Spherical);
    const std::vector<EcpCenter> cs = make_ecp(mol, d.ecps);
    const std::size_t n = b.nbf(), nn = n * n;
    const int na = static_cast<int>(mol.size());
    const Vec D = random_matrix(n, 77);
    Vec Ds(nn);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) Ds[i * n + j] = 0.5 * (D[i * n + j] + D[j * n + i]);
    const Vec H1 = ecp_hessian(b, cs, D, opts(1));
    const std::vector<int> all = iota(na);
    const Vec X1 = ecp_deriv_atoms(b, cs, all, opts(1));
    for (int nt : {3, 8}) {
      const Vec Hn = ecp_hessian(b, cs, D, opts(nt));
      const Vec Xn = ecp_deriv_atoms(b, cs, all, opts(nt));
      INFO(nt << " threads vs 1");
      CHECK(std::memcmp(Hn.data(), H1.data(), H1.size() * sizeof(double)) == 0);
      CHECK(std::memcmp(Xn.data(), X1.data(), X1.size() * sizeof(double)) == 0);
    }
    // default options (screening is not used): the same doubles
    const Vec Hdef = ecp_hessian(b, cs, D);
    CHECK(std::memcmp(Hdef.data(), H1.data(), H1.size() * sizeof(double)) == 0);
    const Vec Hs = ecp_hessian(b, cs, Ds, opts(1));
    CHECK(max_abs_diff(H1, Hs) <= 1e-13 * maxabs(H1));
    check_structure("threads case", H1, na, true);
    // subsets, order and repeats: the same doubles as the full list
    const std::vector<int> sub = {na - 1, 0, na - 1, 1};
    const Vec Xs = ecp_deriv_atoms(b, cs, sub, opts(3));
    REQUIRE(Xs.size() == 3 * sub.size() * nn);
    for (std::size_t k = 0; k < sub.size(); ++k)
      CHECK(std::memcmp(Xs.data() + 3 * k * nn, X1.data() + 3 * static_cast<std::size_t>(sub[k]) * nn,
                        3 * nn * sizeof(double)) == 0);
    // an atom with neither shells nor centres: zeros
    const std::vector<int> far = {na + 2};
    CHECK(maxabs(ecp_deriv_atoms(b, cs, far)) == 0.0);
  }
}

TEST_CASE("ecp_hessian / ecp_deriv_atoms: argument errors and conventions") {
  const Def2& d = def2();
  const std::vector<Atom> mol = hi();
  const Basis b = make_basis(mol, d.basis, Angular::Spherical);
  const std::vector<EcpCenter> cs = make_ecp(mol, d.ecps);
  REQUIRE(cs.size() == 1);
  const std::size_t n = b.nbf();
  const Vec D = random_matrix(n, 5);
  Vec out(36, 1.0);
  CHECK_THROWS_AS(ecp_hessian(b, cs, D.data(), 1, out.data()), std::invalid_argument);  // natom too small
  CHECK_THROWS_AS(ecp_hessian(b, cs, nullptr, 2, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(ecp_hessian(b, cs, D.data(), 2, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(ecp_hessian(b, cs, Vec(n * n - 1)), std::invalid_argument);
  std::vector<EcpCenter> far = cs;
  far[0].atom = 2;  // centre atom >= natom
  CHECK_THROWS_AS(ecp_hessian(b, far, D.data(), 2, out.data()), std::invalid_argument);
  // l = 9 is beyond the Hessian limit (l + 2 shells), allowed for the first derivative
  const Basis b9({shell(9, {0.0, 0.0, 0.0}, {1.0}, {1.0}, 1, 0), shell(0, {0.0, 0.0, 1.5}, {1.0}, {1.0}, 1, 1)},
                 Angular::Spherical);
  const std::vector<EcpCenter> c9 = {gauss_center({0.0, 0.5, 0.5}, 1, 2)};
  CHECK_THROWS_AS(ecp_hessian(b9, c9, random_matrix(b9.nbf(), 2)), std::invalid_argument);
  CHECK(ecp_deriv_atoms(b9, c9, std::vector<int>{0, 1}).size() == 6 * b9.nbf() * b9.nbf());
  // shells without atom, negative atoms
  std::vector<Shell> noatom = shells_of(b);
  noatom[0].atom = -1;
  const Basis bn(noatom, Angular::Spherical);
  CHECK_THROWS_AS(ecp_hessian(bn, cs, D), std::invalid_argument);
  CHECK_THROWS_AS(ecp_deriv_atoms(bn, cs, std::vector<int>{0}), std::invalid_argument);
  CHECK_THROWS_AS(ecp_deriv_atoms(b, cs, std::vector<int>{-1}), std::invalid_argument);
  // the vector overload: natom from shells and centres
  ecp_hessian(b, cs, D.data(), 2, out.data());
  const Vec H = ecp_hessian(b, cs, D);
  REQUIRE(H.size() == 36);
  CHECK(std::memcmp(H.data(), out.data(), 36 * sizeof(double)) == 0);
  std::vector<EcpCenter> c3 = cs;
  c3[0].atom = 3;  // centre on a shell-less atom 3 (at the I position)
  CHECK(ecp_hessian(b, c3, D).size() == 144);
  // no centres: zeros; empty atom list: nothing written
  CHECK(maxabs(ecp_hessian(b, {}, D)) == 0.0);
  CHECK(maxabs(ecp_deriv_atoms(b, {}, std::vector<int>{0, 1})) == 0.0);
  CHECK(ecp_deriv_atoms(b, cs, std::vector<int>{}).empty());
  // a fixed centre: the functions still move in its field, its rows are dropped
  std::vector<EcpCenter> fixed = cs;
  fixed[0].atom = -1;
  const Vec Hf = ecp_hessian(b, fixed, D);
  CHECK(Hf.size() == 36);
  CHECK(maxabs(Hf) > 0.0);
  // an ECP-centre atom below -1 is treated as fixed, exactly as -1 (ecp_gradient does the same: not an error)
  std::vector<EcpCenter> fixed5 = cs;
  fixed5[0].atom = -5;
  CHECK(std::memcmp(ecp_hessian(b, fixed5, D).data(), Hf.data(), Hf.size() * sizeof(double)) == 0);
  const Vec Gf = ecp_gradient(b, fixed, D);
  CHECK_NOTHROW((void)ecp_gradient(b, fixed5, D));
  CHECK(ecp_gradient(b, fixed5, D) == Gf);
  const Vec Xf = ecp_deriv_atoms(b, fixed, std::vector<int>{0, 1});
  CHECK(ecp_deriv_atoms(b, fixed5, std::vector<int>{0, 1}) == Xf);
  // every centre and shell on one atom: zero
  std::vector<Shell> one = shells_of(b);
  for (Shell& s : one) s.atom = 0;
  std::vector<EcpCenter> c0 = cs;
  c0[0].atom = 0;
  const Basis b1(one, Angular::Spherical);
  CHECK(maxabs(ecp_hessian(b1, c0, D)) == 0.0);
  CHECK(maxabs(ecp_deriv_atoms(b1, c0, std::vector<int>{0})) == 0.0);
}

TEST_CASE("C ABI bite_ecp_hessian / bite_ecp_deriv_atoms mirror the C++ API") {
  // IRb: both atoms carry an ECP and functions (def2-SVP and ECP28MWB from one file)
  using bite::testing::detail::atom_ang;
  const std::vector<Atom> atoms = {atom_ang(53, 0.0, 0.0, 0.0), atom_ang(37, 0.4, -0.3, 3.2)};
  const std::string path = root() + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs";
  std::vector<int> Z;
  Vec xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.c_str(), 2, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  bite_ecp_set* set = nullptr;
  REQUIRE(bite_load_gaussian94_ecp(&set, path.c_str()) == BITE_OK);
  bite_ecp_centers* hc = nullptr;
  REQUIRE(bite_make_ecp(&hc, set, 2, Z.data(), xyz.data()) == BITE_OK);
  const Basis b = make_basis(atoms, load_gaussian94(path), Angular::Spherical);
  const std::vector<EcpCenter> cs = make_ecp(atoms, load_gaussian94_ecp(path));
  const std::size_t n = b.nbf();
  const int64_t nn = static_cast<int64_t>(n * n);
  const Vec D = random_matrix(n, 71);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  Vec h(36);
  CHECK(bite_ecp_hessian(hb, hc, nullptr, 2, D.data(), nn, h.data(), 36, &o) == BITE_OK);
  const Vec ref = ecp_hessian(b, cs, D, opts(1));
  CHECK(std::memcmp(h.data(), ref.data(), 36 * sizeof(double)) == 0);
  CHECK(bite_ecp_hessian(hb, hc, nullptr, 2, D.data(), nn, h.data(), 35, &o) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_ecp_hessian(hb, hc, nullptr, 2, D.data(), nn - 1, h.data(), 36, &o) != BITE_OK);
  CHECK(bite_ecp_hessian(hb, hc, nullptr, 1, D.data(), nn, h.data(), 36, &o) != BITE_OK);  // centre atom 1 >= natom
  // every shell on atom 0, natom 2: the Rb functions now move with I; equals the C++ call with those atoms
  std::vector<int64_t> sa(b.nshell(), 0);
  std::vector<Shell> s0 = shells_of(b);
  for (Shell& s : s0) s.atom = 0;
  CHECK(bite_ecp_hessian(hb, hc, sa.data(), 2, D.data(), nn, h.data(), 36, nullptr) == BITE_OK);
  const Vec ref0 = ecp_hessian(Basis(s0, Angular::Spherical), cs, D, opts(1));
  CHECK(std::memcmp(h.data(), ref0.data(), 36 * sizeof(double)) == 0);
  // deriv_atoms
  const std::vector<int64_t> at64 = {1, 0, 1};
  const std::vector<int> at = {1, 0, 1};
  const std::size_t need = 3 * at.size() * n * n;
  Vec x(need);
  CHECK(bite_ecp_deriv_atoms(hb, hc, nullptr, 2, at64.data(), 3, x.data(), static_cast<int64_t>(need), &o) == BITE_OK);
  const Vec xref = ecp_deriv_atoms(b, cs, at, opts(1));
  CHECK(std::memcmp(x.data(), xref.data(), need * sizeof(double)) == 0);
  CHECK(bite_ecp_deriv_atoms(hb, hc, nullptr, 2, at64.data(), 3, x.data(), static_cast<int64_t>(need) - 1, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  const std::vector<int64_t> bad = {2};
  CHECK(bite_ecp_deriv_atoms(hb, hc, nullptr, 2, bad.data(), 1, x.data(), static_cast<int64_t>(need), &o) != BITE_OK);
  // shell atoms (NULL shell_atom: Rb shells on atom 1) and centre atoms (I on 0, Rb on 1) must be < natom, as bite_ecp_gradient
  CHECK(bite_ecp_deriv_atoms(hb, hc, nullptr, 1, at64.data(), 1, x.data(), static_cast<int64_t>(need), &o) != BITE_OK);
  CHECK(bite_ecp_gradient(hb, hc, nullptr, 1, D.data(), nn, h.data(), 3, &o) != BITE_OK);
  CHECK(bite_ecp_deriv_atoms(hb, hc, sa.data(), 1, at64.data(), 1, x.data(), static_cast<int64_t>(need), &o) != BITE_OK);
  CHECK(bite_ecp_gradient(hb, hc, sa.data(), 1, D.data(), nn, h.data(), 3, &o) != BITE_OK);  // centre atom 1 >= natom
  CHECK(bite_ecp_deriv_atoms(hb, hc, nullptr, 2, nullptr, 1, x.data(), static_cast<int64_t>(need), &o) != BITE_OK);
  CHECK(bite_ecp_centers_destroy(hc) == BITE_OK);
  CHECK(bite_ecp_set_destroy(set) == BITE_OK);
  bite_basis_destroy(hb);
}

namespace {
double peak_rss_mb() {  // VmHWM of this process (Linux), 0 elsewhere
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::stod(line.substr(6)) / 1024.0;
  return 0.0;
}
}  // namespace

TEST_CASE("timing: ecp_hessian and ecp_deriv_atoms vs ecp_gradient, iodobenzene def2-TZVP" * doctest::skip()) {
  // the system of bench/scf_cases_ecp.hpp (DUSK's end-to-end ECP case): planar C6H5I, def2-TZVP + ECP28MWB on I
  BasisSet tz = load_gaussian94(root() + "/data/basis/def2-tzvp.gbs");
  const std::string ifile = root() + "/tests/unit/data/def2_tzvp_ecp_I.gbs";
  {
    const BasisSet iod = load_gaussian94(ifile);
    const auto s = iod.shells(53);
    tz.set_element(53, std::vector<ElementShell>(s.begin(), s.end()));
  }
  const EcpSet ecps = load_gaussian94_ecp(ifile);
  const double A = bohr_per_angstrom;
  std::vector<Atom> phi;
  for (int k = 0; k < 6; ++k) phi.push_back({6, {1.397 * A * std::cos(kPiE * k / 3.0), 1.397 * A * std::sin(kPiE * k / 3.0), 0.0}});
  phi.push_back({53, {3.497 * A, 0.0, 0.0}});
  for (int k = 1; k < 6; ++k) phi.push_back({1, {2.481 * A * std::cos(kPiE * k / 3.0), 2.481 * A * std::sin(kPiE * k / 3.0), 0.0}});
  const Basis b = make_basis(phi, tz, Angular::Spherical);
  const std::vector<EcpCenter> cs = make_ecp(phi, ecps);
  const int na = static_cast<int>(phi.size());
  const std::size_t n = b.nbf();
  const Vec D = random_matrix(n, 17);
  Vec g(3 * static_cast<std::size_t>(na)), H(9 * static_cast<std::size_t>(na) * na);
  const std::vector<int> all = iota(na);
  Vec X(3 * all.size() * n * n);
  auto best = [](int reps, auto&& f) {
    double t = 1e300;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      f();
      t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return t;
  };
  const double m0 = peak_rss_mb();
  for (const int nt : {1, 8}) {
    ExecOptions scr;
    scr.nthreads = nt;
    const double tg = best(5, [&] { ecp_gradient(b, cs, D.data(), na, g.data(), scr); });
    const double tg0 = best(5, [&] { ecp_gradient(b, cs, D.data(), na, g.data(), opts(nt)); });
    const double m1 = peak_rss_mb();
    const double th = best(5, [&] { ecp_hessian(b, cs, D.data(), na, H.data(), opts(nt)); });
    const double m2 = peak_rss_mb();
    const double tx = best(3, [&] { ecp_deriv_atoms(b, cs, all, X.data(), opts(nt)); });
    const double m3 = peak_rss_mb();
    MESSAGE("iodobenzene def2-TZVP+ECP (" << na << " atoms, " << n << " bf), " << nt << " thread(s): ecp_gradient "
            << tg * 1e3 << " ms (screening default), " << tg0 * 1e3 << " ms (off); ecp_hessian " << th * 1e3 << " ms = "
            << th / tg << " / " << th / tg0 << " gradients; ecp_deriv_atoms (all atoms, " << X.size() * 8.0 / 1e6
            << " MB out) " << tx * 1e3 << " ms = " << tx / tg0 << " gradients (off). Peak RSS MB: start " << m0
            << ", after gradients " << m1 << ", after Hessian " << m2 << ", after deriv_atoms " << m3);
  }
}
