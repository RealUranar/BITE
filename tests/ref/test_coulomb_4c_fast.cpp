// Pair-data entry point kernel::coulomb_4c(ShellPairData, ShellPairData, ...) vs libcint.
//
// Criterion as in test_coulomb_4c.cpp: for total angular momentum L <= kStrictL
//   |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise (common/compare.hpp);
// above kStrictL libcint itself is not accurate to that level (evidence in test_coulomb_4c.cpp), and a
// block passes if
//   |ours - ref| <= 1e-12 + 1e-10 |ref| + kLooseRel max|ref| + kSpreadFactor * S_cint
// with S_cint = libcint's own permutational spread of the block ((cd|ab), (ba|dc), (dc|ba)), AND our
// own results are strictly consistent under the same permutations. The libcint-limited criterion is also
// applied to a block with L <= kStrictL that fails the strict test, but only if libcint is provably not
// self-consistent at the strict level for that block (its permutational spread exceeds the strict tol).
// omega < 0 references are libcint(0) - libcint(|omega|) (exact identity; libcint's erfc kernel is less
// accurate, see check_quartets).
// Pair data are built once per shell pair and reused for every quartet (the driver pattern); every
// block must also be bit-identical to the ShellView entry point (same pair data, same arithmetic).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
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
#include "integrals/pair_data.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using Quartet = std::array<std::size_t, 4>;

constexpr int kStrictL = 12;
constexpr double kLooseRel = 1e-9;
constexpr double kSpreadFactor = 4.0;
constexpr int kPerm3[3][4] = {{2, 3, 0, 1}, {1, 0, 3, 2}, {3, 2, 1, 0}};

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

// Pair data of every ordered shell pair of a basis, built on first use and kept (driver pattern).
class PairCache {
 public:
  explicit PairCache(const Basis& b) : b_(b) {}
  const kernel::ShellPairData& get(std::size_t i, std::size_t j) {
    const auto key = std::make_pair(i, j);
    auto it = d_.find(key);
    if (it != d_.end()) return it->second;
    return d_.emplace(key, kernel::make_shell_pair_data(b_.shell(i), b_.shell(j), b_.angular(), arena_)).first->second;
  }

 private:
  const Basis& b_;
  kernel::Workspace arena_;
  std::map<std::pair<std::size_t, std::size_t>, kernel::ShellPairData> d_;
};

struct Stats {
  long blocks = 0, strict = 0, loose = 0;
  double worst_strict = 0.0;  // max |d| / (1e-12 + 1e-10 |ref|)
};
Stats g_stats;

std::size_t block_size(const Basis& b, const Quartet& q) {
  std::size_t n = 1;
  for (std::size_t x : q) n *= static_cast<std::size_t>(kernel::block_dim(b.shell(x), b.angular()));
  return n;
}

Vec ours_pair(const Basis& b, PairCache& pc, const Quartet& q, double omega, kernel::Workspace& ws) {
  Vec out(block_size(b, q), std::nan(""));
  kernel::coulomb_4c(pc.get(q[0], q[1]), pc.get(q[2], q[3]), omega, ws, out.data());
  return out;
}

Vec ours_view(const Basis& b, const Quartet& q, double omega, kernel::Workspace& ws) {
  Vec out(block_size(b, q), std::nan(""));
  kernel::coulomb_4c(b.shell(q[0]), b.shell(q[1]), b.shell(q[2]), b.shell(q[3]), omega, b.angular(), ws, out.data());
  return out;
}

Vec unpermute(const Vec& blk_perm, const int dim[4], const int p[4]) {
  Vec out(blk_perm.size());
  std::size_t f = 0;
  int idx[4];
  for (idx[0] = 0; idx[0] < dim[0]; ++idx[0])
    for (idx[1] = 0; idx[1] < dim[1]; ++idx[1])
      for (idx[2] = 0; idx[2] < dim[2]; ++idx[2])
        for (idx[3] = 0; idx[3] < dim[3]; ++idx[3], ++f) {
          std::size_t g = 0;
          for (int x = 0; x < 4; ++x) g = g * static_cast<std::size_t>(dim[p[x]]) + static_cast<std::size_t>(idx[p[x]]);
          out[f] = blk_perm[g];
        }
  return out;
}

// Checks the quartets of one basis through the pair-data entry point.
void check_quartets(const std::string& name, const Basis& b, const std::vector<Quartet>& qs, double omega) {
  kernel::Workspace ws;
  PairCache pc(b);
  ref::CintEnv env({&b});
  auto cint = [&](const Quartet& q) {
    const std::initializer_list<std::pair<int, std::size_t>> sh = {{0, q[0]}, {0, q[1]}, {0, q[2]}, {0, q[3]}};
    if (omega >= 0.0) {
      env.set_omega(omega);
      return env.block(ref::RefOp::Coulomb4c, sh);
    }
    // erfc: libcint(0) - libcint(erf |omega|) (exact identity). libcint's own erfc kernel is less accurate:
    // e.g. a (44|22) block (general contraction) deviates by 6e-11 (3e-8 relative) from ours, while ours
    // agrees with this reference to 5e-14 and libcint's erfc block is permutation-consistent (systematic).
    env.set_omega(0.0);
    Vec r = env.block(ref::RefOp::Coulomb4c, sh);
    env.set_omega(-omega);
    const Vec e = env.block(ref::RefOp::Coulomb4c, sh);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] -= e[i];
    return r;
  };
  for (const Quartet& q : qs) {
    int L = 0;
    for (std::size_t x : q) L += b.shell(x).l;
    const Vec ours = ours_pair(b, pc, q, omega, ws);
    const Vec r = cint(q);
    const std::string label = name + " (" + std::to_string(q[0]) + "," + std::to_string(q[1]) + "|" +
                              std::to_string(q[2]) + "," + std::to_string(q[3]) + ") L=" + std::to_string(L) + " " +
                              an(b.angular()) + " omega=" + std::to_string(omega);
    ++g_stats.blocks;
    {  // bit-identical to the ShellView entry point
      const Vec v = ours_view(b, q, omega, ws);
      INFO(label << ": pair-data entry differs from the ShellView entry");
      CHECK(v == ours);
    }
    if (L <= kStrictL) {
      const CompareResult res = compare(ours, r);
      if (res.ok) {
        ++g_stats.strict;
        for (std::size_t i = 0; i < r.size(); ++i) {
          const double d = std::abs(ours[i] - r[i]);
          g_stats.worst_strict = std::max(g_stats.worst_strict, d / (1e-12 + 1e-10 * std::abs(r[i])));
        }
        continue;
      }
      // fails strictly: accepted only if libcint is not self-consistent at the strict level for this block
      // (then the libcint-limited criterion below applies; observed at L = 12 with general contractions:
      // libcint's (ab|cd) and (ba|dc) differ by 1.6e-11, ours agree with its (ba|dc) to 7e-18)
    }
    int dim[4];
    for (int x = 0; x < 4; ++x) dim[x] = kernel::block_dim(b.shell(q[static_cast<std::size_t>(x)]), b.angular());
    double s_cint = 0.0, s_cint_ratio = 0.0, s_ours_ratio = 0.0;
    for (const auto& p : kPerm3) {
      const Quartet qp = {q[static_cast<std::size_t>(p[0])], q[static_cast<std::size_t>(p[1])],
                          q[static_cast<std::size_t>(p[2])], q[static_cast<std::size_t>(p[3])]};
      const Vec rc = unpermute(cint(qp), dim, p);
      const Vec oc = unpermute(ours_pair(b, pc, qp, omega, ws), dim, p);
      for (std::size_t i = 0; i < r.size(); ++i) {
        const double dc = std::abs(rc[i] - r[i]);
        s_cint = std::max(s_cint, dc);
        s_cint_ratio = std::max(s_cint_ratio, dc / (1e-12 + 1e-10 * std::abs(r[i])));
        const double d = std::abs(oc[i] - ours[i]);
        s_ours_ratio = std::max(s_ours_ratio, std::isfinite(d) ? d / (1e-12 + 1e-10 * std::abs(ours[i])) : 1e300);
      }
    }
    if (L <= kStrictL) {
      INFO(label << ": fails the strict criterion; libcint permutational spread / strict tol = " << s_cint_ratio);
      CHECK(s_cint_ratio > 1.0);
    }
    ++g_stats.loose;
    const double refmax = maxabs(r);
    double worst = 0.0;
    for (std::size_t i = 0; i < r.size(); ++i) {
      const double d = std::abs(ours[i] - r[i]);
      const double tol = 1e-12 + 1e-10 * std::abs(r[i]) + kLooseRel * refmax + kSpreadFactor * s_cint;
      worst = std::max(worst, std::isfinite(d) ? d / tol : 1e300);
    }
    INFO(label << " (libcint-limited): worst |d|/tol = " << worst << ", libcint spread " << s_cint
               << ", our permutational spread / strict tol = " << s_ours_ratio);
    CHECK(worst <= 1.0);
    CHECK(s_ours_ratio <= 1.0);
  }
}


// (ij|kl) with i >= j, k >= l, ij >= kl (the quartets the 8-fold-symmetric driver computes)
std::vector<Quartet> unique_quartets(const Basis& b) {
  std::vector<Quartet> qs;
  const std::size_t n = b.nshell();
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j)
      for (std::size_t k = 0; k <= i; ++k)
        for (std::size_t l = 0; l <= k; ++l)
          if (k * (k + 1) / 2 + l <= i * (i + 1) / 2 + j) qs.push_back({i, j, k, l});
  return qs;
}

std::vector<Quartet> random_quartets(std::mt19937_64& rng, std::size_t nshell, int count) {
  bite::testing::uniform_int_distribution<std::size_t> u(0, nshell - 1);
  std::vector<Quartet> qs;
  for (int i = 0; i < count; ++i) qs.push_back({u(rng), u(rng), u(rng), u(rng)});
  return qs;
}

}  // namespace

TEST_CASE("coulomb_4c(pair, pair) vs libcint: molecules, reused pair data") {
  const BasisSet svp = load("def2-svp");
  std::mt19937_64 rng(77);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis w = make_basis(water(), svp, ang);
    // spherical: every unique quartet (each pair reused for many quartets); cartesian: a sample
    check_quartets("water/def2-svp", w, ang == Angular::Spherical ? unique_quartets(w) : random_quartets(rng, w.nshell(), 300),
                   0.0);
  }
  const Basis tz = make_basis(water(), load("cc-pvtz"), Angular::Spherical);  // general contractions, f shells
  check_quartets("water/cc-pvtz", tz, random_quartets(rng, tz.nshell(), 400), 0.0);
  const Basis bz = make_basis(benzene(), svp, Angular::Spherical);
  check_quartets("benzene/def2-svp", bz, random_quartets(rng, bz.nshell(), 300), 0.0);
}

TEST_CASE("coulomb_4c(pair, pair) vs libcint: random classes, general contractions, omega, coincident centres") {
  std::mt19937_64 rng(5151);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 3), ul(0, 4);
  const double omegas[] = {0.0, 0.3, -0.3};
  for (int n = 0; n < 100; ++n) {
    const Angular ang = n % 2 ? Angular::Cartesian : Angular::Spherical;
    const double omega = omegas[n % 3];
    int l[4];
    for (int& x : l) x = ul(rng);
    if (n < 16) {  // all (ss|ss)-(pp|pp)-type combinations of l <= 1 first (fast paths)
      for (int x = 0; x < 4; ++x) l[x] = (n >> x) & 1;
    }
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, {l[x], unp(rng), unc(rng)}));
    switch (n % 6) {  // coincident centres
      case 1: sh[1].center = sh[0].center; break;
      case 2: sh[3].center = sh[2].center; break;
      case 3: sh[2].center = sh[0].center; break;
      case 4: sh[1].center = sh[2].center = sh[3].center = sh[0].center; break;
      default: break;
    }
    const Basis b(sh, ang);
    // the quartet, a repeated shell pair (ab|ab) and repeated shells (aa|bb), (ab|ba)
    check_quartets("random #" + std::to_string(n), b, {{0, 1, 2, 3}, {0, 1, 0, 1}, {0, 0, 3, 3}, {2, 3, 3, 2}}, omega);
  }
}

TEST_CASE("coulomb_4c(pair, pair) vs libcint: higher classes and (6,6|6,6) with general contraction") {
  std::mt19937_64 rng(6666);
  // a few high classes, block-wise (libcint-limited criterion above L = 12)
  const int classes[][4] = {{3, 3, 3, 3}, {4, 2, 3, 1}, {5, 0, 4, 4}, {4, 4, 4, 4}, {6, 6, 0, 0}, {6, 3, 6, 2}};
  int c = 0;
  for (const auto& l : classes) {
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, l[x], c < 3 ? 2 : 1, 2, 1.0));
    const Basis b(sh, c % 2 ? Angular::Cartesian : Angular::Spherical);
    check_quartets("class #" + std::to_string(c), b, {{0, 1, 2, 3}}, c % 3 == 2 ? -0.3 : 0.0);
    ++c;
  }
  // (6,6|6,6), L = 24, general contraction: cartesian vs libcint (libcint-limited), spherical vs the generic
  // cart->sph transformation (kernel::cart_to_sph_4, an independent code path) of our cartesian block,
  // and the exact identity erf + erfc = full
  for (double omega : {0.0, 0.3}) {
    std::vector<Shell> sh;
    for (int x = 0; x < 4; ++x) sh.push_back(random_shell(rng, 6, 1, 2, 0.5));
    const Basis bc(sh, Angular::Cartesian), bs(sh, Angular::Spherical);
    if (omega == 0.0) check_quartets("(66|66) gc", bc, {{0, 1, 2, 3}}, omega);  // libcint (66|66) blocks are slow
    kernel::Workspace ws;
    const kernel::ShellPairData ab = kernel::make_shell_pair_data(bs.shell(0), bs.shell(1), Angular::Spherical, ws);
    const kernel::ShellPairData cd = kernel::make_shell_pair_data(bs.shell(2), bs.shell(3), Angular::Spherical, ws);
    Vec v(block_size(bs, {0, 1, 2, 3}));
    kernel::coulomb_4c(ab, cd, omega, ws, v.data());
    Vec cart(block_size(bc, {0, 1, 2, 3}));
    kernel::coulomb_4c(bs.shell(0), bs.shell(1), bs.shell(2), bs.shell(3), omega, Angular::Cartesian, ws, cart.data());
    Vec ref(v.size());
    kernel::cart_to_sph_4(1, bs.shell(0), bs.shell(1), bs.shell(2), bs.shell(3), cart.data(), ref.data(), ws);
    const double floor = 1e-13 * maxabs(cart);
    double worst = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i)
      worst = std::max(worst, std::abs(v[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i]) + floor));
    INFO("(66|66) sph vs cart_to_sph(cart), omega=" << omega << ": worst |d|/tol = " << worst);
    CHECK(worst <= 1.0);
    if (omega > 0.0) {
      Vec full(v.size()), erfc(v.size());
      kernel::coulomb_4c(ab, cd, 0.0, ws, full.data());
      kernel::coulomb_4c(ab, cd, -omega, ws, erfc.data());
      double d = 0.0;
      for (std::size_t i = 0; i < v.size(); ++i) d = std::max(d, std::abs(v[i] + erfc[i] - full[i]));
      INFO("erf + erfc - full: " << d << " (max|cart| " << maxabs(cart) << ")");
      CHECK(d <= 1e-13 * maxabs(cart));
    }
  }
}

TEST_CASE("coulomb_4c(pair, pair): rejects mismatched pair data") {
  std::mt19937_64 rng(3);
  const Basis bs = random_basis(rng, {{1, 2, 1}, {2, 1, 1}}, Angular::Spherical);
  const Basis bc = random_basis(rng, {{1, 2, 1}, {0, 1, 1}}, Angular::Cartesian);
  kernel::Workspace ws;
  const kernel::ShellPairData ps = kernel::make_shell_pair_data(bs.shell(0), bs.shell(1), Angular::Spherical, ws);
  const kernel::ShellPairData pc = kernel::make_shell_pair_data(bc.shell(0), bc.shell(1), Angular::Cartesian, ws);
  const kernel::ShellPairData one = kernel::make_one_centre_data(bs.shell(0), Angular::Spherical, ws, true);
  Vec out(4096);
  CHECK_THROWS_AS(kernel::coulomb_4c(ps, pc, 0.0, ws, out.data()), std::invalid_argument);   // Angular mismatch
  CHECK_THROWS_AS(kernel::coulomb_4c(ps, one, 0.0, ws, out.data()), std::invalid_argument);  // one-centre data
  CHECK_NOTHROW(kernel::coulomb_4c(ps, ps, 0.0, ws, out.data()));
}

TEST_CASE("coulomb_4c(pair, pair): report") {
  std::printf("[coulomb_4c_fast] %ld blocks (%ld strict, %ld libcint-limited), strict worst max|d|/tol = %.3e\n",
              g_stats.blocks, g_stats.strict, g_stats.loose, g_stats.worst_strict);
  std::fflush(stdout);
  CHECK(g_stats.blocks > 0);
}
