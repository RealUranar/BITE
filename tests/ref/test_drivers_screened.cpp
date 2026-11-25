// Screened whole-tensor drivers (default rigorous screening, threshold 1e-14) and the packed /
// pair-list three-centre layouts vs libcint, on the test molecule set + decane; thread-count
// independence (1/4/16/32 threads, bit-identical) also for Estimate mode; packed == dense == pairs.
// Criterion vs libcint: |ours - ref| <= 1e-12 + 1e-10 |ref| (common/compare.hpp); with a looser
// screening threshold tau the absolute tolerance is tau + 1e-12.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

void check(const std::string& label, const Vec& ours, const Vec& ref, double abs_tol = 1e-12) {
  const CompareResult r = compare(ours, ref, abs_tol);
  INFO(label << ": " << describe(r, ours, ref));
  CHECK(r.ok);
}

bool bit_equal(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

std::uint64_t hash(const Vec& v) {
  std::uint64_t h = 1469598103934665603ull;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
  for (std::size_t i = 0; i < v.size() * sizeof(double); ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

ExecOptions opt(int nt, double omega = 0.0, double tau = 1e-14, Screening::Mode mode = Screening::Mode::Rigorous) {
  ExecOptions o;
  o.nthreads = nt;
  o.omega = omega;
  o.screening.threshold = tau;
  o.screening.mode = mode;
  return o;
}

std::vector<ShellPair> all_pairs(const Basis& b) {
  std::vector<ShellPair> p;
  for (std::uint32_t i = 0; i < b.nshell(); ++i)
    for (std::uint32_t j = 0; j <= i; ++j) p.push_back({i, j});
  return p;
}

/// packed [pair(mu>=nu)][P] from a dense [mu][nu][P]
Vec pack(const Vec& dense, std::size_t n, std::size_t m) {
  Vec p(n * (n + 1) / 2 * m);
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu <= mu; ++nu)
      std::memcpy(p.data() + packed_pair_index(mu, nu) * m, dense.data() + (mu * n + nu) * m, m * sizeof(double));
  return p;
}

/// pair-list blocks from a dense [mu][nu][P]
Vec pairs_from_dense(const Vec& dense, const Basis& o, std::size_t m, const std::vector<ShellPair>& list) {
  const std::size_t n = o.nbf();
  Vec r;
  for (const ShellPair& p : list) {
    const ShellView a = o.shell(p.i), b = o.shell(p.j);
    for (int x = 0; x < a.nfunc; ++x)
      for (int y = 0; y < b.nfunc; ++y) {
        const double* s = dense.data() + ((a.offset + static_cast<std::size_t>(x)) * n + b.offset + static_cast<std::size_t>(y)) * m;
        r.insert(r.end(), s, s + m);
      }
  }
  return r;
}

/// packed three-centre tensor vs libcint, block by block (no dense reference in memory)
void check_packed_vs_cint(const std::string& label, const Basis& o, const Basis& x, const Vec& packed, ref::RefOp op,
                          double omega) {
  ref::CintEnv env({&o, &x});
  env.set_omega(omega);
  const std::size_t m = x.nbf();
  double max_abs = 0.0, worst = 0.0;
  std::size_t nbad = 0;
  for (std::size_t i = 0; i < o.nshell(); ++i)
    for (std::size_t j = 0; j <= i; ++j)
      for (std::size_t k = 0; k < x.nshell(); ++k) {
        const Vec blk = env.block(op, {{0, i}, {0, j}, {1, k}});
        const ShellView a = o.shell(i), b = o.shell(j), c = x.shell(k);
        const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc),
                          dk = static_cast<std::size_t>(c.nfunc);
        for (std::size_t xa = 0; xa < di; ++xa)
          for (std::size_t yb = 0; yb < (i == j ? xa + 1 : dj); ++yb)
            for (std::size_t z = 0; z < dk; ++z) {
              const double r = blk[(xa * dj + yb) * dk + z];
              const double v = packed[packed_pair_index(a.offset + xa, b.offset + yb) * m + c.offset + z];
              const double d = std::fabs(v - r);
              max_abs = std::max(max_abs, d);
              const double ratio = d / (1e-12 + 1e-10 * std::fabs(r));
              worst = std::max(worst, ratio);
              if (ratio > 1.0) ++nbad;
            }
      }
  std::printf("[drivers-screened] %s vs libcint: max_abs %.3e, worst err/tol %.3f\n", label.c_str(), max_abs, worst);
  INFO(label << ": max_abs " << max_abs << " worst ratio " << worst << " bad " << nbad);
  CHECK(nbad == 0);
}

}  // namespace

TEST_CASE("screened drivers vs libcint: 3c dense + packed + pairs, small molecules / def2-SVP + jkfit") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  struct Mol {
    const char* name;
    std::vector<Atom> atoms;
  };
  for (const Mol& mol : {Mol{"h2", h2()}, Mol{"water", water()}, Mol{"ammonia", ammonia()}, Mol{"co2", co2()},
                         Mol{"methane", methane()}, Mol{"water dimer 10 A", water_dimer_far()}, Mol{"he", he_single()}})
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      const Basis o = make_basis(mol.atoms, svp, ang);
      const Basis x = make_basis(mol.atoms, jk, ang);
      const std::size_t n = o.nbf(), m = x.nbf();
      const std::string w = std::string(mol.name) + (ang == Angular::Spherical ? " sph" : " cart");
      const Vec r3 = ref::coulomb_3c(o, x), r3e = ref::coulomb_3c(o, x, 0.3), rs = ref::overlap_3c(o, x);
      const Vec j3 = coulomb_3c(o, x);
      check("coulomb_3c " + w, j3, r3);
      check("coulomb_3c erf " + w, coulomb_3c(o, x, opt(0, 0.3)), r3e);
      check("coulomb_3c estimate " + w, coulomb_3c(o, x, opt(0, 0.0, 1e-14, Screening::Mode::Estimate)), r3);
      check("coulomb_3c tau=1e-10 " + w, coulomb_3c(o, x, opt(0, 0.0, 1e-10)), r3, 1e-10 + 1e-12);
      const Vec s3 = overlap_3c(o, x);
      check("overlap_3c " + w, s3, rs);
      check("overlap_3c tau=1e-10 " + w, overlap_3c(o, x, opt(0, 0.0, 1e-10)), rs, 1e-10 + 1e-12);
      // packed / pairs == dense, bit for bit
      CHECK_MESSAGE(bit_equal(coulomb_3c_packed(o, x), pack(j3, n, m)), "coulomb packed == dense " << w);
      CHECK_MESSAGE(bit_equal(overlap_3c_packed(o, x), pack(s3, n, m)), "overlap packed == dense " << w);
      const std::vector<ShellPair> sig = coulomb_3c_significant_pairs(o, x);
      CHECK_MESSAGE(bit_equal(coulomb_3c_pairs(o, x, sig), pairs_from_dense(j3, o, m, sig)), "coulomb pairs == dense " << w);
      const std::vector<ShellPair> sigs = overlap_3c_significant_pairs(o, x);
      CHECK_MESSAGE(bit_equal(overlap_3c_pairs(o, x, sigs), pairs_from_dense(s3, o, m, sigs)), "overlap pairs == dense " << w);
      CHECK(pair_blocks_size(o, x, sig) == coulomb_3c_pairs(o, x, sig).size());
    }
}

TEST_CASE("screened drivers vs libcint: 4c water dimer, 2c decane, 3c benzene / def2-SVP") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit"), rifit = load("def2-svp-rifit");
  const Basis wd = make_basis(water_dimer_far(), svp, Angular::Spherical);
  check("coulomb_4c water dimer", coulomb_4c(wd), ref::coulomb_4c(wd));
  check("coulomb_4c water dimer omega=0.3", coulomb_4c(wd, opt(0, 0.3)), ref::coulomb_4c(wd, 0.3));
  const Basis dx = make_basis(decane(), jk, Angular::Spherical);
  check("coulomb_2c decane jkfit", coulomb_2c(dx), ref::coulomb_2c(dx));
  const Basis bo = make_basis(benzene(), svp, Angular::Spherical);
  const Basis bx = make_basis(benzene(), rifit, Angular::Spherical);
  const Vec j = coulomb_3c(bo, bx);
  check("coulomb_3c benzene", j, ref::coulomb_3c(bo, bx));
  CHECK(bit_equal(coulomb_3c_packed(bo, bx), pack(j, bo.nbf(), bx.nbf())));
  check("overlap_3c benzene", overlap_3c(bo, bx), ref::overlap_3c(bo, bx));
}

TEST_CASE("screened drivers vs libcint: decane and Fe(CO)5 packed three-centre (block-wise)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  {
    const Basis o = make_basis(decane(), svp, Angular::Spherical);
    const Basis x = make_basis(decane(), jk, Angular::Spherical);
    check_packed_vs_cint("decane coulomb_3c_packed", o, x, coulomb_3c_packed(o, x), ref::RefOp::Coulomb3c, 0.0);
    check_packed_vs_cint("decane coulomb_3c_packed estimate", o, x,
                         coulomb_3c_packed(o, x, opt(0, 0.0, 1e-14, Screening::Mode::Estimate)), ref::RefOp::Coulomb3c, 0.0);
    check_packed_vs_cint("decane overlap_3c_packed", o, x, overlap_3c_packed(o, x), ref::RefOp::Overlap3c, 0.0);
  }
  {
    const Basis o = make_basis(fe_co5(), svp, Angular::Spherical);
    const Basis x = make_basis(fe_co5(), jk, Angular::Spherical);
    check_packed_vs_cint("Fe(CO)5 coulomb_3c_packed", o, x, coulomb_3c_packed(o, x), ref::RefOp::Coulomb3c, 0.0);
    check_packed_vs_cint("Fe(CO)5 coulomb_3c_packed erf", o, x, coulomb_3c_packed(o, x, opt(0, 0.3)), ref::RefOp::Coulomb3c, 0.3);
  }
  std::fflush(stdout);
}

TEST_CASE("screened drivers: bit-identical for 1, 4, 16, 32 threads (incl. Estimate mode, packed, pairs)") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(benzene(), svp, Angular::Spherical);
  const Basis x = make_basis(benzene(), jk, Angular::Spherical);
  const Basis wd = make_basis(water_dimer_far(), svp, Angular::Spherical);
  const Basis wdx = make_basis(water_dimer_far(), jk, Angular::Spherical);
  const Basis dco = make_basis(decane(), svp, Angular::Spherical);
  const Basis dcx = make_basis(decane(), jk, Angular::Spherical);
  const ExecOptions est = opt(1, -0.3, 1e-12, Screening::Mode::Estimate);
  struct Out {
    Vec j3, j3e, s3, p3, pl, j4, j2;
    std::uint64_t dec_j, dec_s;
  };
  const std::vector<ShellPair> sig = coulomb_3c_significant_pairs(wd, wdx);
  auto run = [&](int nt) {
    Out r;
    ExecOptions e = est;
    e.nthreads = nt;
    r.j3 = coulomb_3c(o, x, opt(nt));
    r.j3e = coulomb_3c(o, x, e);
    r.s3 = overlap_3c(o, x, opt(nt, 0.0, 1e-10));
    r.p3 = coulomb_3c_packed(wd, wdx, opt(nt, 0.3));
    r.pl = coulomb_3c_pairs(wd, wdx, sig, opt(nt));
    r.j4 = coulomb_4c(wd, opt(nt, 0.0, 1e-10));
    r.j2 = coulomb_2c(dcx, opt(nt));
    r.dec_j = hash(coulomb_3c_packed(dco, dcx, opt(nt)));
    r.dec_s = hash(overlap_3c_packed(dco, dcx, opt(nt)));
    return r;
  };
  const Out r1 = run(1);
  for (int nt : {4, 16, 32}) {
    const Out r = run(nt);
    const std::string l = " nthreads=" + std::to_string(nt);
    CHECK_MESSAGE(bit_equal(r.j3, r1.j3), "coulomb_3c" << l);
    CHECK_MESSAGE(bit_equal(r.j3e, r1.j3e), "coulomb_3c estimate erfc" << l);
    CHECK_MESSAGE(bit_equal(r.s3, r1.s3), "overlap_3c" << l);
    CHECK_MESSAGE(bit_equal(r.p3, r1.p3), "coulomb_3c_packed" << l);
    CHECK_MESSAGE(bit_equal(r.pl, r1.pl), "coulomb_3c_pairs" << l);
    CHECK_MESSAGE(bit_equal(r.j4, r1.j4), "coulomb_4c" << l);
    CHECK_MESSAGE(bit_equal(r.j2, r1.j2), "coulomb_2c" << l);
    CHECK_MESSAGE(r.dec_j == r1.dec_j, "decane coulomb_3c_packed" << l);
    CHECK_MESSAGE(r.dec_s == r1.dec_s, "decane overlap_3c_packed" << l);
  }
}

TEST_CASE("screened drivers: argument checks of the new entry points") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(water(), svp, Angular::Spherical);
  const Basis x = make_basis(water(), jk, Angular::Spherical);
  const Basis xc = make_basis(water(), jk, Angular::Cartesian);
  const std::vector<ShellPair> bad{{0, 1}};
  CHECK_THROWS_AS(coulomb_3c_pairs(o, x, bad), std::invalid_argument);
  const std::vector<ShellPair> oob{{static_cast<std::uint32_t>(o.nshell()), 0}};
  CHECK_THROWS_AS(overlap_3c_pairs(o, x, oob), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_packed(o, xc), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_packed(o, x, static_cast<double*>(nullptr)), std::invalid_argument);
  CHECK(coulomb_3c_pairs(o, x, std::vector<ShellPair>{}).empty());
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  CHECK(coulomb_3c_packed(empty, x).empty());
  CHECK(coulomb_3c_significant_pairs(empty, x).empty());
  // all pairs listed == packed
  const std::vector<ShellPair> all = all_pairs(o);
  CHECK(coulomb_3c_pairs(o, x, all).size() == pair_blocks_size(o, x, all));
}
