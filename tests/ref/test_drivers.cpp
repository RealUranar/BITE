// Whole-tensor drivers (gtoint/drivers.hpp) vs libcint whole tensors, thread-count independence,
// exact symmetry, argument checks, informational timing.
// Criterion: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "gtoint/gtoint.hpp"
#include "libcint_adapter.hpp"

using namespace gtoint;
using namespace gtoint::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(GTOINT_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

const char* ang_name(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

void check(const std::string& label, const Vec& ours, const Vec& ref) {
  const CompareResult r = compare(ours, ref);
  INFO(label << ": " << describe(r, ours, ref));
  CHECK(r.ok);
}

bool bit_equal(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

ExecOptions opt(int nthreads, double omega = 0.0) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  return o;
}

// libcint omega < 0: erfc = full - erf (libcint's own erfc kernels are less accurate, see test_coulomb_2c3c)
template <class F>
Vec ref_omega(F&& f, double omega) {
  if (omega >= 0.0) return f(omega);
  Vec r = f(0.0);
  const Vec erf = f(-omega);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= erf[i];
  return r;
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

std::vector<PointCharge> extra_charges() {
  return {{-0.215, {0.31, -0.83, 1.42}}, {0.6, {50.0, 0.0, 0.0}}, {1.25, {-0.2, 0.45, -0.9}}};
}

// libcint mixed (bra|ket) two-centre Coulomb, [P in bra][Q in ket]
Vec cint_mixed_2c(const Basis& bra, const Basis& ket, double omega) {
  ref::CintEnv env({&bra, &ket});
  env.set_omega(omega);
  const std::size_t nb = bra.nbf(), nk = ket.nbf();
  Vec m(nb * nk);
  for (std::size_t i = 0; i < bra.nshell(); ++i)
    for (std::size_t j = 0; j < ket.nshell(); ++j) {
      const Vec blk = env.block(ref::RefOp::Coulomb2c, {{0, i}, {1, j}});
      const ShellView a = bra.shell(i), b = ket.shell(j);
      const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
      for (std::size_t x = 0; x < di; ++x)
        for (std::size_t y = 0; y < dj; ++y) m[(a.offset + x) * nk + b.offset + y] = blk[x * dj + y];
    }
  return m;
}

// libcint second moment 9 comps (xx xy xz yx yy yz zx zy zz) -> our 6 (xx xy xz yy yz zz)
Vec second6(const Vec& nine, std::size_t n2) {
  Vec r;
  for (int c : {0, 1, 2, 4, 5, 8}) r.insert(r.end(), nine.begin() + c * n2, nine.begin() + (c + 1) * n2);
  return r;
}

// ---- exact symmetry ---------------------------------------------------------------------------------
bool sym2(const Vec& m, std::size_t n, std::size_t ncomp = 1) {
  for (std::size_t c = 0; c < ncomp; ++c)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (m[(c * n + i) * n + j] != m[(c * n + j) * n + i]) return false;
  return true;
}
bool sym3(const Vec& t, std::size_t n, std::size_t m) {
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < i; ++j)
      for (std::size_t k = 0; k < m; ++k)
        if (t[(i * n + j) * m + k] != t[(j * n + i) * m + k]) return false;
  return true;
}
bool sym4(const Vec& t, std::size_t n) {
  auto at = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d) { return t[((a * n + b) * n + c) * n + d]; };
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b)
      for (std::size_t c = 0; c < n; ++c)
        for (std::size_t d = 0; d < n; ++d) {
          const double v = at(a, b, c, d);
          if (v != at(b, a, c, d) || v != at(a, b, d, c) || v != at(c, d, a, b)) return false;
        }
  return true;
}

}  // namespace

// =================================================================================================
// one-electron
// =================================================================================================

TEST_CASE("drivers vs libcint: one-electron, water and benzene / def2-SVP") {
  const BasisSet svp = load("def2-svp");
  const std::array<double, 3> org = {0.27, -0.61, 0.95};
  struct Mol {
    const char* name;
    std::vector<Atom> atoms;
    bool both;
  };
  for (const Mol& mol : {Mol{"water", water(), true}, Mol{"benzene", benzene(), false}})
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      if (!mol.both && ang == Angular::Cartesian) continue;
      const Basis b = make_basis(mol.atoms, svp, ang);
      const std::size_t n2 = b.nbf() * b.nbf();
      const std::string w = std::string(mol.name) + " " + ang_name(ang);
      check("overlap " + w, overlap(b), ref::overlap(b));
      check("kinetic " + w, kinetic(b), ref::kinetic(b));
      check("nuclear (nuclei) " + w, nuclear(b, nuclei(mol.atoms)), ref::nuclear(b, nuclei(mol.atoms)));
      const auto xq = extra_charges();
      check("nuclear (extra) " + w, nuclear(b, xq), ref::nuclear(b, xq));
      check("dipole " + w, multipole(b, org, 1), ref::dipole(b, org));
      check("second moment " + w, multipole(b, org, 2), second6(ref::second_moment(b, org), n2));
      check("multipole order 0 " + w, multipole(b, org, 0), ref::overlap(b));
      CHECK(nuclear(b, {}) == Vec(n2, 0.0));
    }
}

TEST_CASE("drivers vs libcint: mixed bra/ket overlap and Coulomb") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit"), tz = load("def2-tzvp");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis a = make_basis(water(), svp, ang);
    const Basis b = make_basis(water(), tz, ang);
    const Basis c = make_basis(water(), jk, ang);
    check(std::string("overlap(svp, tzvp) ") + ang_name(ang), overlap(a, b), ref::overlap(a, b));
    check(std::string("overlap(tzvp, svp) ") + ang_name(ang), overlap(b, a), ref::overlap(b, a));
    for (double omega : {0.0, 0.3})
      check(std::string("coulomb_2c(svp, jkfit) ") + ang_name(ang) + " omega=" + std::to_string(omega),
            coulomb_2c(a, c, opt(0, omega)), cint_mixed_2c(a, c, omega));
    // mixed with identical bases equals the single-basis driver
    check("overlap(a, a)", overlap(a, a), overlap(a));
    check("coulomb_2c(c, c)", coulomb_2c(c, c, opt(0, 0.2)), coulomb_2c(c, opt(0, 0.2)));
  }
}

// =================================================================================================
// two- and three-centre
// =================================================================================================

TEST_CASE("drivers vs libcint: coulomb_2c, water and benzene / def2-universal-jkfit, omega") {
  const BasisSet jk = load("def2-universal-jkfit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis w = make_basis(water(), jk, ang);
    for (double omega : {0.0, 0.3, -0.3, 5.0}) {
      const Vec ref = ref_omega([&](double o) { return ref::coulomb_2c(w, o); }, omega);
      check(std::string("coulomb_2c water ") + ang_name(ang) + " omega=" + std::to_string(omega),
            coulomb_2c(w, opt(0, omega)), ref);
    }
  }
  const Basis bz = make_basis(benzene(), jk, Angular::Spherical);
  check("coulomb_2c benzene sph", coulomb_2c(bz), ref::coulomb_2c(bz));
  check("coulomb_2c benzene sph omega=0.3", coulomb_2c(bz, opt(0, 0.3)), ref::coulomb_2c(bz, 0.3));
}

TEST_CASE("drivers vs libcint: coulomb_3c / overlap_3c, water / def2-SVP / jkfit, omega") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis o = make_basis(water(), svp, ang);
    const Basis x = make_basis(water(), jk, ang);
    for (double omega : {0.0, 0.3, -0.3, 5.0}) {
      const Vec ref = ref_omega([&](double om) { return ref::coulomb_3c(o, x, om); }, omega);
      check(std::string("coulomb_3c water ") + ang_name(ang) + " omega=" + std::to_string(omega),
            coulomb_3c(o, x, opt(0, omega)), ref);
    }
    check(std::string("overlap_3c water ") + ang_name(ang), overlap_3c(o, x), ref::overlap_3c(o, x));
  }
}

TEST_CASE("drivers vs libcint: benzene / def2-SVP 3c (rifit) spherical") {
  const BasisSet svp = load("def2-svp"), rifit = load("def2-svp-rifit");
  const Basis o = make_basis(benzene(), svp, Angular::Spherical);
  const Basis x = make_basis(benzene(), rifit, Angular::Spherical);
  check("coulomb_3c benzene", coulomb_3c(o, x), ref::coulomb_3c(o, x));
  check("coulomb_3c benzene omega=0.3", coulomb_3c(o, x, opt(0, 0.3)), ref::coulomb_3c(o, x, 0.3));
  check("overlap_3c benzene", overlap_3c(o, x), ref::overlap_3c(o, x));
}

// =================================================================================================
// four-centre
// =================================================================================================

TEST_CASE("drivers vs libcint: coulomb_4c, water / def2-SVP, omega") {
  const BasisSet svp = load("def2-svp");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis o = make_basis(water(), svp, ang);
    for (double omega : {0.0, 0.3, -0.3}) {
      const Vec ref = ref_omega([&](double om) { return ref::coulomb_4c(o, om); }, omega);
      check(std::string("coulomb_4c water ") + ang_name(ang) + " omega=" + std::to_string(omega),
            coulomb_4c(o, opt(0, omega)), ref);
    }
  }
}

// =================================================================================================
// thread independence, exact symmetry
// =================================================================================================

TEST_CASE("drivers: results are bit-identical for 1, 4 and 16 threads and exactly symmetric") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis o = make_basis(water(), svp, ang);
    const Basis x = make_basis(water(), jk, ang);
    const Basis big = make_basis(benzene(), svp, ang);
    const auto q = nuclei(water());
    const std::array<double, 3> org = {0.1, 0.2, 0.3};
    const std::size_t n = o.nbf(), m = x.nbf();
    const std::string w = ang_name(ang);

    struct Out {
      Vec s, t, v, mp, j2, j3, s3, j4, sx, bs;
    };
    auto run = [&](int nt) {
      Out r;
      r.s = overlap(o, opt(nt));
      r.t = kinetic(o, opt(nt));
      r.v = nuclear(o, q, opt(nt));
      r.mp = multipole(o, org, 3, opt(nt));
      r.j2 = coulomb_2c(x, opt(nt, 0.25));
      r.j3 = coulomb_3c(o, x, opt(nt, 0.25));
      r.s3 = overlap_3c(o, x, opt(nt));
      r.j4 = coulomb_4c(o, opt(nt, 0.25));
      r.sx = overlap(o, x, opt(nt));
      r.bs = kinetic(big, opt(nt));
      return r;
    };
    const Out r1 = run(1);
    for (int nt : {4, 16}) {
      const Out r = run(nt);
      const std::string l = w + " nthreads=" + std::to_string(nt);
      CHECK_MESSAGE(bit_equal(r.s, r1.s), "overlap " << l);
      CHECK_MESSAGE(bit_equal(r.t, r1.t), "kinetic " << l);
      CHECK_MESSAGE(bit_equal(r.v, r1.v), "nuclear " << l);
      CHECK_MESSAGE(bit_equal(r.mp, r1.mp), "multipole " << l);
      CHECK_MESSAGE(bit_equal(r.j2, r1.j2), "coulomb_2c " << l);
      CHECK_MESSAGE(bit_equal(r.j3, r1.j3), "coulomb_3c " << l);
      CHECK_MESSAGE(bit_equal(r.s3, r1.s3), "overlap_3c " << l);
      CHECK_MESSAGE(bit_equal(r.j4, r1.j4), "coulomb_4c " << l);
      CHECK_MESSAGE(bit_equal(r.sx, r1.sx), "mixed overlap " << l);
      CHECK_MESSAGE(bit_equal(r.bs, r1.bs), "benzene kinetic " << l);
    }
    CHECK_MESSAGE(sym2(r1.s, n), "overlap symmetric " << w);
    CHECK_MESSAGE(sym2(r1.t, n), "kinetic symmetric " << w);
    CHECK_MESSAGE(sym2(r1.v, n), "nuclear symmetric " << w);
    CHECK_MESSAGE(sym2(r1.mp, n, 10), "multipole symmetric " << w);
    CHECK_MESSAGE(sym2(r1.j2, m), "coulomb_2c symmetric " << w);
    CHECK_MESSAGE(sym2(r1.bs, big.nbf()), "benzene kinetic symmetric " << w);
    CHECK_MESSAGE(sym3(r1.j3, n, m), "coulomb_3c symmetric in mu,nu " << w);
    CHECK_MESSAGE(sym3(r1.s3, n, m), "overlap_3c symmetric in mu,nu " << w);
    CHECK_MESSAGE(sym4(r1.j4, n), "coulomb_4c 8-fold symmetric " << w);
  }
}

TEST_CASE("drivers: pointer and vector overloads agree; single-thread default options") {
  const Basis o = make_basis(water(), load("def2-svp"), Angular::Spherical);
  Vec a(o.nbf() * o.nbf(), -1.0);
  overlap(o, a.data());
  CHECK(bit_equal(a, overlap(o)));
  Vec k(o.nbf() * o.nbf(), -1.0);
  kinetic(o, k.data(), opt(1));
  CHECK(bit_equal(k, kinetic(o, opt(3))));
}

// =================================================================================================
// argument checks
// =================================================================================================

TEST_CASE("drivers: argument checks") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis sph = make_basis(water(), svp, Angular::Spherical);
  const Basis cart = make_basis(water(), svp, Angular::Cartesian);
  const Basis aux_cart = make_basis(water(), jk, Angular::Cartesian);
  CHECK_THROWS_AS(overlap(sph, cart), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c(sph, cart), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c(sph, aux_cart), std::invalid_argument);
  CHECK_THROWS_AS(overlap_3c(sph, aux_cart), std::invalid_argument);
  CHECK_THROWS_AS(overlap(sph, static_cast<double*>(nullptr)), std::invalid_argument);
  CHECK_THROWS_AS(multipole(sph, {0, 0, 0}, 5), std::invalid_argument);
  CHECK_THROWS_AS(multipole(sph, {0, 0, 0}, -1), std::invalid_argument);
  // empty basis: empty tensors
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  CHECK(overlap(empty).empty());
  CHECK(coulomb_3c(empty, empty).empty());
  CHECK(coulomb_4c(empty).empty());
}

// =================================================================================================
// timing (informational)
// =================================================================================================

TEST_CASE("drivers: wall time water / def2-SVP (informational)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(water(), svp, Angular::Spherical);
  const Basis x = make_basis(water(), jk, Angular::Spherical);
  using clk = std::chrono::steady_clock;
  for (int nt : {1, 8}) {
    double t3 = 1e300, t4 = 1e300;
    for (int rep = 0; rep < 3; ++rep) {
      auto t0 = clk::now();
      const Vec a = coulomb_3c(o, x, opt(nt));
      auto t1 = clk::now();
      const Vec b = coulomb_4c(o, opt(nt));
      auto t2 = clk::now();
      t3 = std::min(t3, std::chrono::duration<double>(t1 - t0).count());
      t4 = std::min(t4, std::chrono::duration<double>(t2 - t1).count());
      CHECK(!a.empty());
      CHECK(!b.empty());
    }
    std::printf("[drivers] water def2-SVP sph, %d thread(s): coulomb_3c (jkfit) %.1f ms, coulomb_4c %.1f ms\n", nt,
                1e3 * t3, 1e3 * t4);
  }
  std::fflush(stdout);
}
