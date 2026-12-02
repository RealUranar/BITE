// Whole-tensor derivative drivers (bite/derivatives.hpp, ip1 form) and DerivEngine blocks on real molecules
// vs libcint gradient integrals (reference/libcint_adapter_deriv.hpp, converted to d/d centre).
// Criterion: |ours - ref| <= 1e-11 + 1e-9 |ref| element-wise (no loosening needed for these bases).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "libcint_adapter.hpp"
#include "libcint_adapter_deriv.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

void check(const std::string& label, const Vec& ours, const Vec& ref) {
  const CompareResult r = compare(ours, ref, 1e-11, 1e-9);
  INFO(label << ": " << describe(r, ours, ref));
  CHECK(r.ok);
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

ExecOptions with_omega(double w) {
  ExecOptions o;
  o.omega = w;
  return o;
}

Vec random_matrix(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

Vec to_vec(std::span<const double> s) { return Vec(s.begin(), s.end()); }

}  // namespace

TEST_CASE("deriv drivers vs libcint: water def2-SVP one-electron (ip1 tensors, charge derivative)") {
  const auto atoms = water();
  const BasisSet svp = load("def2-svp");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(atoms, svp, ang);
    const std::string tag = std::string("water/def2-SVP ") + an(ang);
    check(tag + " overlap_deriv", overlap_deriv(b), ref::overlap_deriv(b));
    check(tag + " kinetic_deriv", kinetic_deriv(b), ref::kinetic_deriv(b));
    std::vector<PointCharge> q = nuclei(atoms);
    q.push_back({-0.35, {0.4, 1.2, -0.7}});
    check(tag + " nuclear_deriv", nuclear_deriv(b, q), ref::nuclear_deriv(b, q));
    // operator part contracted with a non-symmetric matrix
    const std::size_t n = b.nbf();
    const Vec D = random_matrix(n, 5);
    const Vec ours = nuclear_charge_deriv(b, q, D);
    const Vec T = ref::nuclear_charge_deriv(b, q);
    Vec r(3 * q.size(), 0.0);
    for (std::size_t k = 0; k < q.size(); ++k)
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t e = 0; e < n * n; ++e) r[3 * k + x] += D[e] * T[(k * 3 + x) * n * n + e];
    check(tag + " nuclear_charge_deriv", ours, r);
  }
}

TEST_CASE("deriv drivers vs libcint: water def2-SVP / def2-universal-jkfit, 2c and 3c, omega 0 +-0.3") {
  const auto atoms = water();
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, svp, ang);
    const Basis aux = make_basis(atoms, jk, ang);
    for (double w : {0.0, 0.3, -0.3}) {
      const std::string tag = std::string("water ") + an(ang) + " omega=" + std::to_string(w);
      auto ref_w = [&](auto&& f) {
        if (w >= 0.0) return f(w);
        Vec r = f(0.0);
        const Vec e = f(-w);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
        return r;
      };
      check(tag + " coulomb_2c_deriv", coulomb_2c_deriv(aux, with_omega(w)),
            ref_w([&](double o) { return ref::coulomb_2c_deriv(aux, o); }));
      check(tag + " coulomb_3c_deriv_orb", coulomb_3c_deriv_orb(orb, aux, with_omega(w)),
            ref_w([&](double o) { return ref::coulomb_3c_deriv_orb(orb, aux, o); }));
      check(tag + " coulomb_3c_deriv_aux", coulomb_3c_deriv_aux(orb, aux, with_omega(w)),
            ref_w([&](double o) { return ref::coulomb_3c_deriv_aux(orb, aux, o); }));
    }
  }
}

TEST_CASE("local Gaussian ECP matrix and gradient vs libcint three-centre overlaps") {
  const Basis orb = make_basis(water(), load("def2-svp"), Angular::Cartesian);
  const std::size_t n = orb.nbf();
  const Shell gaussian{.l = 0, .center = {0.4, -0.3, 0.7}, .exponents = {1.25, 0.27},
                       .coefficients = {-0.75, 0.35}};
  const Basis aux({gaussian}, Angular::Cartesian, Normalization::Raw);
  const EcpCenter center{gaussian.center, 3, EcpPotential{0, 0, {{2, 1.25, -0.75}, {2, 0.27, 0.35}}, {}}};
  const std::span<const EcpCenter> centers(&center, 1);
  const ExecOptions opt{.nthreads = 3, .screening = Screening::off()};
  const Vec D = random_matrix(n, 29);
  check("local ECP matrix", ecp(orb, centers, opt), ref::overlap_3c(orb, aux));

  std::vector<std::size_t> atom(n);
  for (std::size_t i = 0; i < orb.nshell(); ++i) {
    const auto shell = orb.shell(i);
    std::fill_n(atom.begin() + shell.offset, shell.nfunc, static_cast<std::size_t>(shell.atom));
  }
  const Vec da = ref::overlap_3c_deriv_orb(orb, aux);
  Vec expected(12, 0.0);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu < n; ++nu) {
        const double a = D[mu * n + nu] * da[(x * n + mu) * n + nu];
        const double b = D[mu * n + nu] * da[(x * n + nu) * n + mu];
        expected[3 * atom[mu] + x] += a;
        expected[3 * atom[nu] + x] += b;
        expected[3 * static_cast<std::size_t>(center.atom) + x] -= a + b;
      }
  check("local ECP gradient", ecp_gradient(orb, centers, D, opt), expected);
}

TEST_CASE("deriv drivers vs libcint: three-centre overlap derivative (water def2-SVP / def2-SVP)") {
  // auxiliary = the orbital basis itself (l <= 2): total L <= 6 inside libcint's accurate range for int3c1e
  const auto atoms = water();
  const BasisSet svp = load("def2-svp");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, svp, ang);
    check(std::string("water overlap_3c_deriv_orb ") + an(ang), overlap_3c_deriv_orb(orb, orb), ref::overlap_3c_deriv_orb(orb, orb));
    // aux derivative: libcint has no int3c1e_ip2; d/dC = -(d/dA + d/dB) of libcint's ip1 tensor
    const Vec A = ref::overlap_3c_deriv_orb(orb, orb);
    const std::size_t n = orb.nbf();
    Vec r(A.size());
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t p = 0; p < n; ++p)
            r[((x * n + mu) * n + nu) * n + p] = -(A[((x * n + mu) * n + nu) * n + p] + A[((x * n + nu) * n + mu) * n + p]);
    check(std::string("water overlap_3c_deriv_aux ") + an(ang), overlap_3c_deriv_aux(orb, orb), r);
  }
}

TEST_CASE("deriv drivers vs libcint: (mu nu|lam sig) ip1, water def2-SVP (omega 0) and STO-3G (omega +-0.3)") {
  const auto atoms = water();
  {
    const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
    check("water/def2-SVP coulomb_4c_deriv", coulomb_4c_deriv(b), ref::coulomb_4c_deriv(b));
  }
  const BasisSet sto = load("sto-3g");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (double w : {0.3, -0.3}) {
      const Basis b = make_basis(atoms, sto, ang);
      Vec r = ref::coulomb_4c_deriv(b, w > 0 ? w : 0.0);
      if (w < 0) {
        const Vec e = ref::coulomb_4c_deriv(b, -w);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
      }
      check(std::string("water/STO-3G coulomb_4c_deriv ") + an(ang) + " omega=" + std::to_string(w),
            coulomb_4c_deriv(b, with_omega(w)), r);
    }
}

// Sampled DerivEngine blocks (all centres) on larger systems.
namespace {
void sample_blocks(const std::string& tag, const Basis& orb, const Basis& aux, std::span<const PointCharge> q,
                   unsigned seed, int nsample, bool with_4c) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_int_distribution<std::size_t> uo(0, orb.nshell() - 1), ux(0, aux.nshell() - 1);
  ref::CintEnv env({&orb, &aux});
  DerivEngine eng(orb.angular());
  const double omegas[] = {0.0, 0.3, -0.3};
  for (int s = 0; s < nsample; ++s) {
    const std::size_t i = uo(rng), j = uo(rng), k = uo(rng), l = uo(rng), P = ux(rng), Q = ux(rng);
    const double w = omegas[s % 3];
    const ShellView a = orb.shell(i), b = orb.shell(j), c = orb.shell(k), d = orb.shell(l);
    const ShellView xp = aux.shell(P), xq = aux.shell(Q);
    const std::string id = tag + " sample " + std::to_string(s) + " shells (" + std::to_string(i) + "," +
                           std::to_string(j) + "," + std::to_string(k) + "," + std::to_string(l) + "|" +
                           std::to_string(P) + "," + std::to_string(Q) + ") omega=" + std::to_string(w);
    check(id + " overlap", to_vec(eng.overlap(a, b)), ref::overlap_deriv_block(env, {0, i}, {0, j}));
    check(id + " kinetic", to_vec(eng.kinetic(a, b)), ref::kinetic_deriv_block(env, {0, i}, {0, j}));
    check(id + " nuclear_all", to_vec(eng.nuclear_all(a, b, q)), ref::nuclear_deriv_block(env, {0, i}, {0, j}, q));
    check(id + " (P|Q)", to_vec(eng.coulomb(xp, xq, w)), ref::coulomb_2c_deriv_block(env, {1, P}, {1, Q}, w));
    check(id + " (ab|P)", to_vec(eng.coulomb(a, b, xp, w)), ref::coulomb_3c_deriv_block(env, {0, i}, {0, j}, {1, P}, w));
    if (with_4c)
      check(id + " (ab|cd)", to_vec(eng.coulomb(a, b, c, d, w)),
            ref::coulomb_4c_deriv_block(env, {0, i}, {0, j}, {0, k}, {0, l}, w));
  }
}
}  // namespace

TEST_CASE("deriv blocks vs libcint: benzene def2-SVP / def2-universal-jkfit samples") {
  const auto atoms = benzene();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  sample_blocks("benzene", orb, aux, nuclei(atoms), 11, 40, true);
}

TEST_CASE("deriv blocks vs libcint: water cc-pVTZ (one-electron drivers + samples)") {
  const auto atoms = water();
  const BasisSet tz = load("cc-pvtz");
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = make_basis(atoms, tz, ang);
    const std::string tag = std::string("water/cc-pVTZ ") + an(ang);
    check(tag + " overlap_deriv", overlap_deriv(b), ref::overlap_deriv(b));
    check(tag + " kinetic_deriv", kinetic_deriv(b), ref::kinetic_deriv(b));
    check(tag + " nuclear_deriv", nuclear_deriv(b, nuclei(atoms)), ref::nuclear_deriv(b, nuclei(atoms)));
    const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    sample_blocks(tag, b, aux, nuclei(atoms), 12, 20, true);
  }
}

TEST_CASE("deriv blocks vs libcint: Fe(CO)5 def2-SVP samples") {
  const auto atoms = fe_co5();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  sample_blocks("Fe(CO)5", orb, aux, nuclei(atoms), 13, 30, true);
}
