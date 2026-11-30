// Pair-reusing Coulomb entry points (kernel::coulomb_3c / coulomb_2c on ShellPairData) vs libcint.
// Criterion as in test_coulomb_2c3c.cpp: |ours - ref| <= 1e-12 + 1e-10 |ref| element-wise where libcint
// is trustworthy (3c total L <= 11, 2c L <= 15); above that the libcint-limited bound
//     |d| <= 1e-12 + 1e-10 |ref| + 5e-9 S,   S = max(max|ref|, max|our cartesian block|)
// documented there. omega < 0 references are libcint(0) - libcint(|omega|) (exact identity; libcint's
// own erfc kernels are less accurate, see test_coulomb_2c3c.cpp).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include "common/portable_random.hpp"
#include <string>
#include <vector>

#include "common/compare.hpp"
#include "common/random_shells.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "libcint_adapter.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using ShellId = std::pair<int, std::size_t>;

constexpr int kStrictL2c = 15;
constexpr int kStrictL3c = 11;
constexpr double kLibcintHighL = 5e-9;

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

Vec cint_block(int kind, ref::CintEnv& env, std::initializer_list<ShellId> sh, double omega) {
  const ref::RefOp op = kind == 0 ? ref::RefOp::Coulomb2c : ref::RefOp::Coulomb3c;
  if (omega >= 0.0) {
    env.set_omega(omega);
    return env.block(op, sh);
  }
  env.set_omega(0.0);
  Vec r = env.block(op, sh);
  env.set_omega(-omega);
  const Vec erf = env.block(op, sh);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] -= erf[i];
  env.set_omega(0.0);
  return r;
}

// strict, or libcint-limited with scale S
void check(const std::string& label, const Vec& ours, const Vec& ref, bool high, double cart_scale) {
  REQUIRE(ours.size() == ref.size());
  if (!high) {
    const CompareResult res = compare(ours, ref);
    INFO(label << ": " << describe(res, ours, ref));
    CHECK(res.ok);
    return;
  }
  const double S = std::max(maxabs(ref), cart_scale);
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = std::abs(ours[i] - ref[i]);
    worst = std::max(worst, std::isfinite(d) ? d / (1e-12 + 1e-10 * std::abs(ref[i]) + kLibcintHighL * S) : 1e300);
  }
  INFO(label << " (libcint-limited): worst |d|/tol = " << worst);
  CHECK(worst <= 1.0);
}

std::size_t dim(const ShellView& s, Angular ang) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }

const char* an(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

}  // namespace

// One pair data object reused for several auxiliary shells of different l, through both 3c entry
// points (ShellView ket and prebuilt one-centre ket); random l, contractions, coincident centres.
TEST_CASE("coulomb_3c(pair, aux) vs libcint: random pairs reused over several auxiliary shells") {
  std::mt19937_64 rng(4242);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2), ulc(0, 8);
  const double omegas[] = {0.0, 0.3, -0.3};
  kernel::Workspace ws, wpair;
  int cls = 0;
  for (int la = 0; la <= 6; ++la)
    for (int lb = 0; lb <= 6; ++lb, ++cls) {
      const Angular ang = (cls % 2 == 0) ? Angular::Spherical : Angular::Cartesian;
      const double omega = omegas[cls % 3];
      std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      const int lcs[3] = {ulc(rng), ulc(rng), (la + lb) % 9};
      for (int lc : lcs) shells.push_back(random_shell(rng, {lc, unp(rng), unc(rng)}));
      if (cls % 4 == 1) shells[1].center = shells[0].center;
      if (cls % 5 == 2) shells[2].center = shells[0].center;
      const Basis b(shells, ang);
      ref::CintEnv env({&b});
      const ShellView sa = b.shell(0), sb = b.shell(1);
      kernel::Workspace::Scope sp(wpair);
      const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, ang, wpair);
      for (std::size_t k = 2; k < 5; ++k) {
        const ShellView sc = b.shell(k);
        const kernel::ShellPairData cd = kernel::make_one_centre_data(sc, ang, wpair);
        const std::size_t n = dim(sa, ang) * dim(sb, ang) * dim(sc, ang);
        Vec v1(n), v2(n);
        kernel::coulomb_3c(pd, sc, omega, ws, v1.data());
        kernel::coulomb_3c(pd, cd, omega, ws, v2.data());
        const Vec r = cint_block(1, env, {{0, 0}, {0, 1}, {0, k}}, omega);
        const int L = la + lb + sc.l;
        const bool high = L > kStrictL3c;
        double cs = 0.0;
        if (high) {
          Vec cart(static_cast<std::size_t>(kernel::cart_block_dim(sa) * kernel::cart_block_dim(sb) * kernel::cart_block_dim(sc)));
          kernel::coulomb_3c(sa, sb, sc, omega, Angular::Cartesian, ws, cart.data());
          cs = maxabs(cart);
        }
        const std::string label = "(ab|c) pair l=(" + std::to_string(la) + "," + std::to_string(lb) + "|" +
                                  std::to_string(sc.l) + ") " + an(ang) + " omega=" + std::to_string(omega);
        check(label + " [pair, view]", v1, r, high, cs);
        check(label + " [pair, one-centre]", v2, r, high, cs);
        CHECK(v1 == v2);  // same arithmetic
      }
    }
}

// (6,6|8), L = 20: libcint's spherical blocks are not reliable here (e.g. its erf(0.3) block violates its
// own identity erf = full - erfc by 2.5x the block maximum: the cart->sph combination cancels ~6 digits).
// Therefore: cartesian blocks vs libcint (libcint-limited criterion); spherical blocks of the pair entry
// points vs the generic cart->sph (kernel::cart_to_sph_3, an independent code path) of our cartesian
// block, |d| <= 1e-12 + 1e-10 |ref| + 1e-13 max|cartesian|; and the exact identity erf = full - erfc.
TEST_CASE("coulomb_3c(pair, aux): (6,6|8) general contraction, cartesian and spherical, omega +-0.3") {
  std::mt19937_64 rng(66);
  kernel::Workspace ws;
  for (double omega : {0.0, 0.3, -0.3}) {
    std::vector<Shell> sh = {random_shell(rng, 6, 2, 2), random_shell(rng, 6, 2, 2), random_shell(rng, 8, 2, 2)};
    const Basis bc(sh, Angular::Cartesian), bs(sh, Angular::Spherical);
    // cartesian vs libcint
    {
      ref::CintEnv env({&bc});
      const ShellView sa = bc.shell(0), sb = bc.shell(1), sc = bc.shell(2);
      kernel::Workspace::Scope sp(ws);
      const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, Angular::Cartesian, ws);
      const kernel::ShellPairData cd = kernel::make_one_centre_data(sc, Angular::Cartesian, ws);
      Vec v(dim(sa, Angular::Cartesian) * dim(sb, Angular::Cartesian) * dim(sc, Angular::Cartesian));
      kernel::coulomb_3c(pd, cd, omega, ws, v.data());
      check("(66|8) cart omega=" + std::to_string(omega), v, cint_block(1, env, {{0, 0}, {0, 1}, {0, 2}}, omega), true,
            maxabs(v));
    }
    // spherical vs cart_to_sph of the cartesian block (cartesian kernel with spherical coefficients)
    {
      const ShellView sa = bs.shell(0), sb = bs.shell(1), sc = bs.shell(2);
      kernel::Workspace::Scope sp(ws);
      const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, Angular::Spherical, ws);
      const kernel::ShellPairData cd = kernel::make_one_centre_data(sc, Angular::Spherical, ws);
      Vec v(dim(sa, Angular::Spherical) * dim(sb, Angular::Spherical) * dim(sc, Angular::Spherical));
      kernel::coulomb_3c(pd, cd, omega, ws, v.data());
      Vec cart(static_cast<std::size_t>(kernel::cart_block_dim(sa) * kernel::cart_block_dim(sb) * kernel::cart_block_dim(sc)));
      kernel::coulomb_3c(sa, sb, sc, omega, Angular::Cartesian, ws, cart.data());
      Vec ref(v.size());
      kernel::cart_to_sph_3(1, sa, sb, sc, cart.data(), ref.data(), ws);
      const double floor = 1e-13 * maxabs(cart);
      double worst = 0.0;
      for (std::size_t i = 0; i < v.size(); ++i)
        worst = std::max(worst, std::abs(v[i] - ref[i]) / (1e-12 + 1e-10 * std::abs(ref[i]) + floor));
      INFO("(66|8) sph vs cart_to_sph(cart), omega=" << omega << ": worst |d|/tol = " << worst);
      CHECK(worst <= 1.0);
      if (omega > 0.0) {  // erf = full - erfc, exact identity, independent seeds
        Vec full(v.size()), erfc(v.size());
        kernel::coulomb_3c(pd, cd, 0.0, ws, full.data());
        kernel::coulomb_3c(pd, cd, -omega, ws, erfc.data());
        double d = 0.0;
        for (std::size_t i = 0; i < v.size(); ++i) d = std::max(d, std::abs(v[i] - (full[i] - erfc[i])));
        INFO("erf - (full - erfc): " << d << " (max|cart| " << maxabs(cart) << ")");
        CHECK(d <= 1e-13 * maxabs(cart));
      }
    }
  }
}

TEST_CASE("coulomb_2c(one-centre, one-centre) vs libcint: la, lb <= 10, contractions, omega") {
  std::mt19937_64 rng(2025);
  bite::testing::uniform_int_distribution<int> unp(1, 4), unc(1, 3);
  const double omegas[] = {0.0, 0.3, -0.3};
  kernel::Workspace ws;
  int cls = 0;
  for (int la = 0; la <= 10; ++la)
    for (int lb = 0; lb <= 10; ++lb, ++cls) {
      const Angular ang = (cls % 2 == 0) ? Angular::Spherical : Angular::Cartesian;
      const double omega = omegas[cls % 3];
      std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}), random_shell(rng, {lb, unp(rng), unc(rng)})};
      if (cls % 6 == 0) shells[1].center = shells[0].center;
      const Basis b(shells, ang);
      ref::CintEnv env({&b});
      const ShellView sa = b.shell(0), sb = b.shell(1);
      kernel::Workspace::Scope sp(ws);
      const kernel::ShellPairData da = kernel::make_one_centre_data(sa, ang, ws);
      const kernel::ShellPairData db = kernel::make_one_centre_data(sb, ang, ws, /*with_hermite=*/true);
      Vec v(dim(sa, ang) * dim(sb, ang));
      kernel::coulomb_2c(da, db, omega, ws, v.data());
      const bool high = la + lb > kStrictL2c;
      double cs = 0.0;
      if (high) {
        Vec cart(static_cast<std::size_t>(kernel::cart_block_dim(sa) * kernel::cart_block_dim(sb)));
        kernel::coulomb_2c(sa, sb, omega, Angular::Cartesian, ws, cart.data());
        cs = maxabs(cart);
      }
      check("(a|b) one-centre la=" + std::to_string(la) + " lb=" + std::to_string(lb) + " " + an(ang) +
                " omega=" + std::to_string(omega),
            v, cint_block(0, env, {{0, 0}, {0, 1}}, omega), high, cs);
    }
}

TEST_CASE("pair-reusing entry points reject mismatched data") {
  std::mt19937_64 rng(3);
  const Basis bs = random_basis(rng, {{1, 2, 1}, {2, 1, 1}, {0, 1, 1}}, Angular::Spherical);
  const Basis bc = random_basis(rng, {{1, 2, 1}}, Angular::Cartesian);
  kernel::Workspace ws;
  const kernel::ShellPairData pd = kernel::make_shell_pair_data(bs.shell(0), bs.shell(1), Angular::Spherical, ws);
  const kernel::ShellPairData one_s = kernel::make_one_centre_data(bs.shell(2), Angular::Spherical, ws);
  const kernel::ShellPairData one_c = kernel::make_one_centre_data(bc.shell(0), Angular::Cartesian, ws);
  Vec out(4096);
  CHECK_THROWS_AS(kernel::coulomb_3c(pd, one_c, 0.0, ws, out.data()), std::invalid_argument);  // Angular mismatch
  CHECK_THROWS_AS(kernel::coulomb_3c(pd, pd, 0.0, ws, out.data()), std::invalid_argument);     // ket not one-centre
  CHECK_THROWS_AS(kernel::coulomb_2c(pd, one_s, 0.0, ws, out.data()), std::invalid_argument);  // bra not one-centre
  CHECK_NOTHROW(kernel::coulomb_2c(one_s, one_s, 0.0, ws, out.data()));
}

