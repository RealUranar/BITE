// Four-centre Coulomb kernel (ab|cd) vs libcint.
//
// Criterion (strict regime, total angular momentum L = la+lb+lc+ld <= kStrictL):
//   |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp), worst element reported.
// Above kStrictL libcint itself is not accurate to that level; see the comment at kStrictL for the
// evidence and the (libcint-limited) criterion used there.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include "common/portable_random.hpp"
#include <stdexcept>
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/basis_io.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter.hpp"
#include "ref/libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using Quartet = std::array<std::size_t, 4>;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Prints the wall time of a test case.
struct CaseTimer {
  const char* name;
  Clock::time_point t0 = Clock::now();
  explicit CaseTimer(const char* n) : name(n) {}
  ~CaseTimer() {
    std::printf("[coulomb_4c] time %-28s %.2f s\n", name, seconds_since(t0));
    std::fflush(stdout);
  }
  CaseTimer(const CaseTimer&) = delete;
  CaseTimer& operator=(const CaseTimer&) = delete;
};

// ---- libcint accuracy limit ---------------------------------------------------------------------
// libcint (Rys quadrature) loses digits at high total angular momentum. Evidence (random shells,
// cartesian blocks, L = 16..30):
//  * libcint is not self-consistent under the permutational symmetry of (ab|cd): its own
//    (ab|cd), (cd|ab), (ba|dc), (dc|ba) differ by up to ~1e-11 absolute (8e-9 relative to the
//    element) for l <= 6, the same size as its deviation from us; for (10,10|0,0) by up to 4e-7
//    relative (cartesian) and 37% of the block maximum (spherical). Ours agree with each other to
//    ~1e-15 of the block maximum (the test below checks this for every libcint-limited block);
//  * independent 60-digit Decimal evaluations (offline MD script) of the worst elements, e.g.
//    L=23 element 1.02505596172135531e-3: ours 1.02505596172135617e-3, libcint 1.02505595385971e-3;
//    L=16: exact -2.22690634584701234e-3, ours -2.22690634584700670e-3, libcint -2.2269063445123e-3;
//    (10,10|0,0): exact -3.45907682590543069e-4, ours -3.45907682590543340e-4,
//                 libcint (ab|cd) -3.45907551145229e-4, libcint (ba|dc) -3.45907682590542e-4.
// Therefore for L > kStrictL a block passes if
//   |ours - ref| <= 1e-12 + 1e-10 |ref| + kLooseRel max|ref| + kSpreadFactor * S_cint
// where S_cint is libcint's own permutational spread for that block (max over the elements and the
// three permutations above), AND our own results satisfy the strict criterion under the same
// permutations (|ours_perm - ours| <= 1e-12 + 1e-10 |ours|).
// (kStrictL is conservative: the strict criterion was observed to hold up to L = 15.)
constexpr int kStrictL = 12;
constexpr double kLooseRel = 1e-9;
constexpr double kSpreadFactor = 4.0;

constexpr int kPerm3[3][4] = {{2, 3, 0, 1}, {1, 0, 3, 2}, {3, 2, 1, 0}};

struct LStats {
  long nblocks = 0;
  double ratio = 0.0;         // strict: max |d| / (1e-12 + 1e-10 |ref|)
  double scaled = 0.0;        // max |d| / max|ref|
  double cint_spread = 0.0;   // loose: libcint permutational spread, max |d|/(1e-12 + 1e-10|ref|)
  double ours_spread = 0.0;   // loose: our permutational spread, same units
  double d_over_spread = 0.0; // loose: max |ours - libcint| / S_cint (blocks failing the strict test)
  long cint_inconsistent = 0; // loose: blocks where libcint fails the strict criterion against itself
};
LStats g_stats[41];

struct Timing {
  double ours = 0.0, cint = 0.0;
};
Timing g_time;

std::size_t block_size(const ShellView* s, Angular ang) {
  std::size_t n = 1;
  for (int x = 0; x < 4; ++x) n *= static_cast<std::size_t>(kernel::block_dim(s[x], ang));
  return n;
}

Vec ours_block(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
               Angular ang, kernel::Workspace& ws) {
  const ShellView s[4] = {a, b, c, d};
  Vec out(block_size(s, ang), std::nan(""));
  const auto t0 = Clock::now();
  kernel::coulomb_4c(a, b, c, d, omega, ang, ws, out.data());
  g_time.ours += seconds_since(t0);
  return out;
}

// Maps the block of shells (p0 p1 | p2 p3) (in that order) back to the layout of (s0 s1 | s2 s3).
Vec unpermute(const Vec& blk_perm, const int dim[4], const int p[4]) {
  Vec out(blk_perm.size());
  std::size_t f = 0;
  int idx[4];
  for (idx[0] = 0; idx[0] < dim[0]; ++idx[0])
    for (idx[1] = 0; idx[1] < dim[1]; ++idx[1])
      for (idx[2] = 0; idx[2] < dim[2]; ++idx[2])
        for (idx[3] = 0; idx[3] < dim[3]; ++idx[3], ++f) {
          std::size_t g = 0;
          for (int x = 0; x < 4; ++x)
            g = g * static_cast<std::size_t>(dim[p[x]]) + static_cast<std::size_t>(idx[p[x]]);
          out[f] = blk_perm[g];
        }
  return out;
}

// Permutational spread: max |perm - base| and max |perm - base| / (1e-12 + 1e-10 |base|).
struct Spread {
  double abs = 0.0, ratio = 0.0;
};
void add_spread(Spread& s, const Vec& base, const Vec& perm) {
  for (std::size_t i = 0; i < base.size(); ++i) {
    const double d = std::abs(perm[i] - base[i]);
    s.abs = std::max(s.abs, d);
    s.ratio = std::max(s.ratio, std::isfinite(d) ? d / (1e-12 + 1e-10 * std::abs(base[i])) : 1e300);
  }
}

double absmax(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// Strict comparison of a block or tensor with total angular momentum Ltot (<= kStrictL).
void check_strict(const std::string& label, int Ltot, const Vec& ours, const Vec& r) {
  REQUIRE(ours.size() == r.size());
  const double refmax = absmax(r);
  const CompareResult res = compare(ours, r);
  LStats& st = g_stats[Ltot];
  ++st.nblocks;
  for (std::size_t i = 0; i < r.size(); ++i) {
    const double dd = std::abs(ours[i] - r[i]);
    st.ratio = std::max(st.ratio, std::isfinite(dd) ? dd / (1e-12 + 1e-10 * std::abs(r[i])) : 1e300);
    st.scaled = std::max(st.scaled, dd / std::max(refmax, 1e-12));
  }
  INFO(label << " (L=" << Ltot << "): " << describe(res, ours, r) << "; max|ref|=" << refmax);
  CHECK(res.ok);
}

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

// Whole tensor [mu][nu][lam][sig] from our shell blocks.
Vec full_tensor(const Basis& b, double omega) {
  kernel::Workspace ws;
  const std::size_t n = b.nbf();
  const Angular ang = b.angular();
  Vec g(n * n * n * n, std::nan(""));
  Vec blk;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j)
      for (std::size_t k = 0; k < b.nshell(); ++k)
        for (std::size_t l = 0; l < b.nshell(); ++l) {
          const ShellView s[4] = {b.shell(i), b.shell(j), b.shell(k), b.shell(l)};
          std::size_t dim[4];
          for (int x = 0; x < 4; ++x) dim[x] = static_cast<std::size_t>(kernel::block_dim(s[x], ang));
          blk.resize(dim[0] * dim[1] * dim[2] * dim[3]);
          const auto t0 = Clock::now();
          kernel::coulomb_4c(s[0], s[1], s[2], s[3], omega, ang, ws, blk.data());
          g_time.ours += seconds_since(t0);
          std::size_t f = 0;
          for (std::size_t p = 0; p < dim[0]; ++p)
            for (std::size_t q = 0; q < dim[1]; ++q)
              for (std::size_t r = 0; r < dim[2]; ++r)
                for (std::size_t t = 0; t < dim[3]; ++t, ++f)
                  g[((s[0].offset + p) * n + s[1].offset + q) * n * n + (s[2].offset + r) * n + s[3].offset + t] =
                      blk[f];
        }
  return g;
}

Vec cint_tensor(const Basis& b, double omega) {
  const auto t0 = Clock::now();
  Vec r = ref::coulomb_4c(b, omega);
  g_time.cint += seconds_since(t0);
  return r;
}

std::string ang_name(Angular ang) { return ang == Angular::Spherical ? "sph" : "cart"; }

void full_tensor_check(const std::string& name, const Basis& b, double omega = 0.0) {
  REQUIRE(4 * b.max_l() <= kStrictL);
  check_strict(name + " " + ang_name(b.angular()) + " omega=" + std::to_string(omega), 4 * b.max_l(),
               full_tensor(b, omega), cint_tensor(b, omega));
}

// Block-wise comparison of a list of shell quartets (strict or libcint-limited, see kStrictL).
void quartets_check(const std::string& name, const Basis& b, const std::vector<Quartet>& qs, double omega = 0.0) {
  kernel::Workspace ws;
  ref::CintEnv env({&b});
  env.set_omega(omega);
  const Angular ang = b.angular();
  auto cint_block = [&](const Quartet& q) {
    const auto t0 = Clock::now();
    Vec r = env.block(ref::RefOp::Coulomb4c, {{0, q[0]}, {0, q[1]}, {0, q[2]}, {0, q[3]}});
    g_time.cint += seconds_since(t0);
    return r;
  };
  for (const Quartet& q : qs) {
    const ShellView s[4] = {b.shell(q[0]), b.shell(q[1]), b.shell(q[2]), b.shell(q[3])};
    const int Ltot = s[0].l + s[1].l + s[2].l + s[3].l;
    const Vec ours = ours_block(s[0], s[1], s[2], s[3], omega, ang, ws);
    const Vec r = cint_block(q);
    const std::string label = name + " shells (" + std::to_string(q[0]) + "," + std::to_string(q[1]) + "|" +
                              std::to_string(q[2]) + "," + std::to_string(q[3]) + ") " + ang_name(ang) +
                              " omega=" + std::to_string(omega);
    if (Ltot <= kStrictL) {
      check_strict(label, Ltot, ours, r);
      continue;
    }
    // libcint-limited regime
    int dim[4];
    for (int x = 0; x < 4; ++x) dim[x] = kernel::block_dim(s[x], ang);
    Spread sp_cint, sp_ours;
    for (const auto& p : kPerm3) {
      const Quartet qp = {q[p[0]], q[p[1]], q[p[2]], q[p[3]]};
      add_spread(sp_cint, r, unpermute(cint_block(qp), dim, p));
      add_spread(sp_ours, ours, unpermute(ours_block(s[p[0]], s[p[1]], s[p[2]], s[p[3]], omega, ang, ws), dim, p));
    }
    const double s_cint = sp_cint.abs, s_ours = sp_ours.abs;
    const double refmax = absmax(r);
    double worst = 0.0, dmax = 0.0;
    std::size_t wi = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
      const double dd = std::abs(ours[i] - r[i]);
      const double tol = 1e-12 + 1e-10 * std::abs(r[i]) + kLooseRel * refmax + kSpreadFactor * s_cint;
      const double ratio = std::isfinite(dd) ? dd / tol : 1e300;
      dmax = std::max(dmax, dd);
      if (ratio > worst) {
        worst = ratio;
        wi = i;
      }
    }
    LStats& st = g_stats[Ltot];
    ++st.nblocks;
    st.scaled = std::max(st.scaled, dmax / std::max(refmax, 1e-12));
    st.cint_spread = std::max(st.cint_spread, sp_cint.ratio);
    st.ours_spread = std::max(st.ours_spread, sp_ours.ratio);
    if (sp_cint.ratio > 1.0) ++st.cint_inconsistent;
    if (dmax > 1e-12 + 1e-10 * refmax) st.d_over_spread = std::max(st.d_over_spread, dmax / std::max(s_cint, 1e-300));
    INFO(label << " (L=" << Ltot << ", libcint-limited): worst element " << wi << " ours=" << ours[wi]
               << " ref=" << r[wi] << " max|d|=" << dmax << " max|ref|=" << refmax << " libcint spread=" << s_cint
               << " our spread=" << s_ours);
    CHECK(worst <= 1.0);
    // our own results must satisfy the strict criterion under the permutational symmetry
    CHECK(sp_ours.ratio <= 1.0);
  }
}

std::vector<Quartet> random_quartets(std::mt19937_64& rng, std::size_t nshell, int count) {
  bite::testing::uniform_int_distribution<std::size_t> u(0, nshell - 1);
  std::vector<Quartet> qs;
  for (int i = 0; i < count; ++i) qs.push_back({u(rng), u(rng), u(rng), u(rng)});
  return qs;
}

// Random l <= 3 class (la lb | lc ld), shells 0..3 of the returned shell list.
std::vector<Shell> low_l_case(std::mt19937_64& rng, int la, int lb, int lc, int ld) {
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  std::vector<Shell> sh = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)}),
                           random_shell(rng, {lc, unp(rng), unc(rng)}), random_shell(rng, {ld, unp(rng), unc(rng)})};
  const int sel = (la + 2 * lb + 3 * lc + 5 * ld) % 7;  // coincident-centre patterns
  if (sel == 1) sh[1].center = sh[0].center;
  if (sel == 2) sh[3].center = sh[2].center;
  if (sel == 3) sh[2].center = sh[0].center;
  if (sel == 4) sh[1].center = sh[2].center = sh[3].center = sh[0].center;
  return sh;
}

}  // namespace

// ---- full tensors -------------------------------------------------------------------------------

TEST_CASE("coulomb_4c vs libcint: full tensors H2 / water, sto-3g and def2-SVP") {
  const CaseTimer timer("full tensors small");
  for (const char* bs : {"sto-3g", "def2-svp"}) {
    const BasisSet set = load(bs);
    for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
      full_tensor_check(std::string("H2/") + bs, make_basis(h2(), set, ang));
      full_tensor_check(std::string("water/") + bs, make_basis(water(), set, ang));
    }
  }
}

TEST_CASE("coulomb_4c vs libcint: full tensor water / cc-pVTZ spherical") {
  const CaseTimer timer("full tensor cc-pVTZ");
  full_tensor_check("water/cc-pvtz", make_basis(water(), load("cc-pvtz"), Angular::Spherical));
}

// ---- sampled shell quartets of larger molecules -------------------------------------------------

TEST_CASE("coulomb_4c vs libcint: benzene / def2-SVP sampled quartets") {
  const CaseTimer timer("benzene");
  const Basis b = make_basis(benzene(), load("def2-svp"), Angular::Spherical);
  std::mt19937_64 rng(2024);
  quartets_check("benzene/def2-svp", b, random_quartets(rng, b.nshell(), 320));
}

TEST_CASE("coulomb_4c vs libcint: Fe(CO)5 / def2-SVP sampled quartets") {
  const CaseTimer timer("Fe(CO)5");
  const BasisSet set = load("def2-svp");
  std::mt19937_64 rng(31337);
  const Basis bs = make_basis(fe_co5(), set, Angular::Spherical);
  // Fe shells first (all shells of atom 0): bias part of the sample towards the metal
  std::size_t nfe = 0;
  while (bs.shell(nfe).atom == 0) ++nfe;
  std::vector<Quartet> qs = random_quartets(rng, bs.nshell(), 120);
  bite::testing::uniform_int_distribution<std::size_t> ufe(0, nfe - 1), ua(0, bs.nshell() - 1);
  for (int k = 0; k < 60; ++k) qs.push_back({ufe(rng), ufe(rng), ua(rng), k % 2 ? ufe(rng) : ua(rng)});
  quartets_check("Fe(CO)5/def2-svp", bs, qs);
  const Basis bc = make_basis(fe_co5(), set, Angular::Cartesian);
  quartets_check("Fe(CO)5/def2-svp", bc, random_quartets(rng, bc.nshell(), 40));
}

TEST_CASE("coulomb_4c vs libcint: water / cc-pV6Z sampled quartets incl. h and i shells") {
  const CaseTimer timer("cc-pV6Z");
  const Basis b = make_basis(water(), load("cc-pv6z"), Angular::Spherical);
  std::vector<std::size_t> h_shells, i_shells;
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    if (b.shell(s).l == 5) h_shells.push_back(s);
    if (b.shell(s).l == 6) i_shells.push_back(s);
  }
  REQUIRE(i_shells.size() == 1);
  REQUIRE(h_shells.size() >= 3);
  std::mt19937_64 rng(6);
  std::vector<Quartet> qs = random_quartets(rng, b.nshell(), 40);
  const std::size_t io = i_shells[0];
  qs.push_back({io, io, io, io});  // (ii|ii) on oxygen
  bite::testing::uniform_int_distribution<std::size_t> uh(0, h_shells.size() - 1), ua(0, b.nshell() - 1);
  for (int k = 0; k < 20; ++k) {
    Quartet q = {h_shells[uh(rng)], ua(rng), h_shells[uh(rng)], ua(rng)};
    if (k % 3 == 0) q[1] = io;
    if (k % 4 == 1) q[3] = h_shells[uh(rng)];
    qs.push_back(q);
  }
  quartets_check("water/cc-pv6z", b, qs);
}

// ---- random shells ------------------------------------------------------------------------------

TEST_CASE("coulomb_4c vs libcint: random shells, all classes with l <= 3, both angular types") {
  const CaseTimer timer("random l<=3");
  std::mt19937_64 rng(4711);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 3; ++la)
      for (int lb = 0; lb <= 3; ++lb)
        for (int lc = 0; lc <= 3; ++lc)
          for (int ld = 0; ld <= 3; ++ld) {
            const Basis b(low_l_case(rng, la, lb, lc, ld), ang);
            quartets_check("random (" + std::to_string(la) + std::to_string(lb) + "|" + std::to_string(lc) +
                               std::to_string(ld) + ")",
                           b, {Quartet{0, 1, 2, 3}});
          }
}

TEST_CASE("coulomb_4c vs libcint: random shells, sample of classes with l <= 6") {
  const CaseTimer timer("random l<=6");
  std::mt19937_64 rng(8086);
  bite::testing::uniform_int_distribution<int> ul(0, 6), unc(1, 2);
  for (int n = 0; n < 160; ++n) {
    int l[4];
    for (int& x : l) x = ul(rng);
    if (n == 0) l[0] = l[1] = l[2] = l[3] = 6;
    const int Ltot = l[0] + l[1] + l[2] + l[3];
    // keep the cost bounded: fewer primitives for high total angular momentum
    const int npmax = n == 0 ? 1 : Ltot > 16 ? 1 : Ltot > 10 ? 2 : 3;
    bite::testing::uniform_int_distribution<int> unp(1, npmax);
    std::vector<Shell> sh;
    // (66|66) once with nprim = 1, compact geometry so that the block is not negligible
    for (int x : l) sh.push_back(random_shell(rng, {x, unp(rng), n == 0 ? 1 : unc(rng)}, n == 0 ? 0.4 : 2.0));
    if (n % 9 == 4) sh[1].center = sh[0].center;
    if (n % 11 == 5) sh[3].center = sh[1].center;
    const Basis b(sh, Angular::Spherical);
    quartets_check("random l<=6 #" + std::to_string(n), b, {Quartet{0, 1, 2, 3}});
  }
}

TEST_CASE("coulomb_4c vs libcint: selected classes with l up to 10") {
  const CaseTimer timer("l up to 10");
  std::mt19937_64 rng(1010);
  const int classes[][4] = {{8, 0, 0, 0}, {10, 0, 0, 0}, {0, 10, 1, 0}, {10, 0, 10, 0}, {9, 1, 8, 2},
                            {10, 10, 0, 0}, {7, 7, 7, 7}, {10, 10, 10, 0}};
  for (const auto& l : classes) {
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, l[x], 1, 1, 1.0));
    const Basis b(sh, Angular::Spherical);
    quartets_check("class (" + std::to_string(l[0]) + "," + std::to_string(l[1]) + "|" + std::to_string(l[2]) + "," +
                       std::to_string(l[3]) + ")",
                   b, {Quartet{0, 1, 2, 3}});
  }
  // angular momentum outside [0, 10] is rejected
  const double c[3] = {0, 0, 0}, e[1] = {1.0}, w[1] = {1.0};
  const ShellView ok{0, 1, 1, -1, c, e, w, 0, 1, 1};
  ShellView bad = ok;
  bad.l = 11;
  kernel::Workspace ws;
  double out[1];
  CHECK_THROWS_AS(kernel::coulomb_4c(bad, ok, ok, ok, 0.0, Angular::Cartesian, ws, out), std::invalid_argument);
}

// ---- range separation ---------------------------------------------------------------------------

TEST_CASE("coulomb_4c: omega = +-0.3 vs libcint and erf + erfc = full") {
  const CaseTimer timer("omega");
  const BasisSet set = load("def2-svp");
  for (double omega : {0.3, -0.3}) {
    full_tensor_check("water/def2-svp", make_basis(water(), set, Angular::Spherical), omega);
    std::mt19937_64 rng(5150);
    for (int k = 0; k < 40; ++k) {
      const int la = k % 4, lb = (k / 4) % 4, lc = (k * 7) % 4, ld = (k * 3 + 1) % 4;
      const Basis b(low_l_case(rng, la, lb, lc, ld), k % 2 ? Angular::Cartesian : Angular::Spherical);
      quartets_check("random omega (" + std::to_string(la) + std::to_string(lb) + "|" + std::to_string(lc) +
                         std::to_string(ld) + ")",
                     b, {Quartet{0, 1, 2, 3}}, omega);
    }
  }
  // erf + erfc = full (ours), including higher l
  std::mt19937_64 rng(77);
  kernel::Workspace ws;
  double worst = 0.0;
  for (int k = 0; k < 30; ++k) {
    bite::testing::uniform_int_distribution<int> ul(0, 5), unp(1, 2), unc(1, 2);
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, {ul(rng), unp(rng), unc(rng)}));
    if (k % 5 == 0) sh[2].center = sh[0].center;
    const Basis b(sh, Angular::Spherical);
    const ShellView s[4] = {b.shell(0), b.shell(1), b.shell(2), b.shell(3)};
    const Vec full = ours_block(s[0], s[1], s[2], s[3], 0.0, Angular::Spherical, ws);
    Vec sum = ours_block(s[0], s[1], s[2], s[3], 0.4, Angular::Spherical, ws);
    const Vec sr = ours_block(s[0], s[1], s[2], s[3], -0.4, Angular::Spherical, ws);
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += sr[i];
    const CompareResult res = compare(sum, full);
    double ratio = 0.0;
    for (std::size_t i = 0; i < sum.size(); ++i)
      ratio = std::max(ratio, std::abs(sum[i] - full[i]) / (1e-12 + 1e-10 * std::abs(full[i])));
    worst = std::max(worst, ratio);
    INFO("erf+erfc case " << k << ": " << describe(res, sum, full));
    CHECK(res.ok);
  }
  std::printf("[coulomb_4c] erf+erfc=full (l <= 5): worst max|d|/tol = %.3e\n", worst);
}

// ---- symmetry, coincident centres, repeated shells -------------------------------------------------

TEST_CASE("coulomb_4c: 8-fold permutational symmetry (general contractions, distinct shells)") {
  const CaseTimer timer("8-fold");
  std::mt19937_64 rng(1234);
  const Basis b = random_basis(rng, {{2, 3, 2}, {1, 2, 3}, {3, 2, 2}, {0, 3, 2}, {4, 1, 2}}, Angular::Spherical);
  const Vec g = full_tensor(b, 0.0);
  const std::size_t n = b.nbf();
  const double scale = absmax(g);
  double worst = 0.0, worst_ratio = 0.0;
  auto at = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) { return g[((i * n + j) * n + k) * n + l]; };
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t k = 0; k < n; ++k)
        for (std::size_t l = 0; l < n; ++l) {
          const double x = at(i, j, k, l);
          const double v[7] = {at(j, i, k, l), at(i, j, l, k), at(j, i, l, k), at(k, l, i, j),
                               at(l, k, i, j), at(k, l, j, i), at(l, k, j, i)};
          for (double y : v) {
            const double d = std::abs(x - y);
            worst = std::max(worst, std::isfinite(d) ? d : 1e300);
            worst_ratio = std::max(worst_ratio, std::isfinite(d) ? d / (1e-12 + 1e-10 * std::abs(x)) : 1e300);
          }
        }
  std::printf("[coulomb_4c] 8-fold symmetry: max deviation %.3e (max|g| = %.3e), max|d|/tol = %.3e\n", worst, scale,
              worst_ratio);
  CHECK(worst <= 1e-13 * scale);
  CHECK(worst_ratio <= 1.0);
  REQUIRE(4 * b.max_l() > kStrictL);  // l = 4 shell: compare block-wise (strict up to kStrictL)
  std::vector<Quartet> qs;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j)
      for (std::size_t k = 0; k < b.nshell(); ++k)
        for (std::size_t l = 0; l < b.nshell(); ++l)
          if ((i * 125 + j * 25 + k * 5 + l) % 4 == 0) qs.push_back({i, j, k, l});
  quartets_check("8-fold basis", b, qs);
}

TEST_CASE("coulomb_4c: coincident centres and repeated shells vs libcint") {
  const CaseTimer timer("coincident");
  std::mt19937_64 rng(999);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    // shells 0-2 on centre A, 3-4 on centre B: the full tensor contains (aa|aa), (ab|ab), (ab|ba),
    // (aa|bb), one-, two-, three- and four-centre-coincident quartets.
    std::vector<Shell> sh = {random_shell(rng, 0, 3, 2), random_shell(rng, 2, 2, 2), random_shell(rng, 3, 2, 1),
                             random_shell(rng, 1, 3, 2), random_shell(rng, 2, 1, 1)};
    for (int x = 1; x < 3; ++x) sh[static_cast<std::size_t>(x)].center = sh[0].center;
    sh[4].center = sh[3].center;
    full_tensor_check("coincident/repeated", Basis(sh, ang));
    // a single atom: every quartet one-centre (the hardest case for the R recursion: P = Q)
    std::vector<Shell> one = {random_shell(rng, 1, 2, 2), random_shell(rng, 3, 3, 2), random_shell(rng, 2, 2, 1)};
    for (Shell& s : one) s.center = {0.3, -0.7, 1.1};
    full_tensor_check("one-centre", Basis(one, ang));
  }
}

// ---- timing and report ----------------------------------------------------------------------------

TEST_CASE("coulomb_4c: single-thread timing (informational)") {
  // water / def2-SVP, all shell quartets, no symmetry, spherical
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  kernel::Workspace ws;
  const std::size_t mf = static_cast<std::size_t>(b.max_nfunc());
  Vec blk(mf * mf * mf * mf);
  const std::size_t ns = b.nshell();
  auto run_ours = [&] {
    double chk = 0.0;
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j < ns; ++j)
        for (std::size_t k = 0; k < ns; ++k)
          for (std::size_t l = 0; l < ns; ++l) {
            kernel::coulomb_4c(b.shell(i), b.shell(j), b.shell(k), b.shell(l), 0.0, Angular::Spherical, ws, blk.data());
            chk += blk[0];
          }
    return chk;
  };
  ref::CintEnv env({&b});
  std::vector<int> atm_v = (env.atm)(), bas_v = (env.bas)();
  std::vector<double> envd = env.env();
  CINTOpt* opt = nullptr;
  int2e_optimizer(&opt, atm_v.data(), env.natm(), bas_v.data(), env.nbas(), envd.data());
  auto run_cint = [&](CINTOpt* o) {
    double chk = 0.0;
    for (int i = 0; i < static_cast<int>(ns); ++i)
      for (int j = 0; j < static_cast<int>(ns); ++j)
        for (int k = 0; k < static_cast<int>(ns); ++k)
          for (int l = 0; l < static_cast<int>(ns); ++l) {
            int shls[4] = {i, j, k, l};
            int2e_sph(blk.data(), nullptr, shls, atm_v.data(), env.natm(), bas_v.data(), env.nbas(), envd.data(), o,
                      nullptr);
            chk += blk[0];
          }
    return chk;
  };
  run_ours();  // warm-up (workspace growth)
  auto t0 = Clock::now();
  const double c1 = run_ours();
  const double t_ours = seconds_since(t0);
  t0 = Clock::now();
  const double c2 = run_cint(opt);
  const double t_cint_opt = seconds_since(t0);
  t0 = Clock::now();
  run_cint(nullptr);
  const double t_cint = seconds_since(t0);
  CINTdel_optimizer(&opt);
  std::printf("[coulomb_4c] timing water/def2-SVP sph, %zu^4 shell quartets: ours %.3f s, libcint %.3f s "
              "(with optimizer), %.3f s (without)\n",
              ns, t_ours, t_cint_opt, t_cint);
  CHECK(std::isfinite(c1 + c2));

  // single primitive quartets (ff|ff) and (ii|ii), cartesian, distinct centres
  for (int l : {3, 6}) {
    std::mt19937_64 rng(42);
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, l, 1, 1, 1.0));
    const Basis bq(sh, Angular::Cartesian);
    const ShellView s[4] = {bq.shell(0), bq.shell(1), bq.shell(2), bq.shell(3)};
    Vec out(block_size(s, Angular::Cartesian));
    const int reps = l == 3 ? 200 : 3;
    kernel::coulomb_4c(s[0], s[1], s[2], s[3], 0.0, Angular::Cartesian, ws, out.data());
    t0 = Clock::now();
    for (int r = 0; r < reps; ++r) kernel::coulomb_4c(s[0], s[1], s[2], s[3], 0.0, Angular::Cartesian, ws, out.data());
    const double to = seconds_since(t0) / reps;
    ref::CintEnv eq({&bq});
    std::vector<int> qa = (eq.atm)(), qb = (eq.bas)();
    std::vector<double> qe = eq.env();
    int shls[4] = {0, 1, 2, 3};
    int2e_cart(out.data(), nullptr, shls, qa.data(), eq.natm(), qb.data(), eq.nbas(), qe.data(), nullptr, nullptr);
    t0 = Clock::now();
    for (int r = 0; r < reps; ++r)
      int2e_cart(out.data(), nullptr, shls, qa.data(), eq.natm(), qb.data(), eq.nbas(), qe.data(), nullptr, nullptr);
    const double tc = seconds_since(t0) / reps;
    std::printf("[coulomb_4c] timing one primitive quartet (%c%c|%c%c) cartesian: ours %.3e s, libcint %.3e s\n",
                "spdfghi"[l], "spdfghi"[l], "spdfghi"[l], "spdfghi"[l], to, tc);
  }
  std::fflush(stdout);
}

TEST_CASE("coulomb_4c: report worst deviations from libcint per total angular momentum") {
  for (int L = 0; L <= 40; ++L) {
    const LStats& s = g_stats[L];
    if (s.nblocks == 0) continue;
    if (L <= kStrictL)
      std::printf("[coulomb_4c] L=%2d strict  blocks=%5ld max|d|/tol=%.3e max|d|/max|ref|=%.3e\n", L, s.nblocks, s.ratio,
                  s.scaled);
    else
      std::printf("[coulomb_4c] L=%2d libcint-limited blocks=%4ld max|d|/max|ref|=%.3e | permutational spread in "
                  "units of the strict tol: libcint %.3e (%ld blocks > 1), ours %.3e | max|d|/libcint spread=%.3g\n",
                  L, s.nblocks, s.scaled, s.cint_spread, s.cint_inconsistent, s.ours_spread, s.d_over_spread);
  }
  std::printf("[coulomb_4c] accumulated kernel time in comparisons: ours %.2f s, libcint %.2f s\n", g_time.ours,
              g_time.cint);
  std::fflush(stdout);
  CHECK(true);
}
