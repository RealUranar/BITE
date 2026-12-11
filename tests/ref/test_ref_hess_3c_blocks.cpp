// Second-derivative (ab|c) blocks (internal kernel::coulomb_3c_hess, S6 piece 3) vs libcint int3c2e_ipip1 (AA, and
// BB from (b a|c)), int3c2e_ipvip1 (AB), int3c2e_ip1ip2 (AC, and BC from (b a|c)), int3c2e_ipip2 (CC)
// (reference/libcint_adapter_hessian.hpp). Every one of the 45 components is computed directly on both sides.
// Random contracted shells (general contractions, exponents 0.08..60), la, lb <= 4, lc <= 5, separate and coincident
// centres, spherical and cartesian, omega 0 / erf 0.3 / erfc 0.3.
//
// libcint's own accuracy limits the comparison: for high total l and tight primitives (worst with erf) its blocks
// violate translational invariance (sum over the second centre of d^2/dX dY = 0) by up to ~1e-6 of the block
// scale, while bite's blocks satisfy it to ~1e-12. Criterion, element-wise:
//     |bite - libcint| <= 1e-14 + 1e-10 S + 1e-9 |ref| + 2 I_lc,     S = max |ref| of the 45-component block,
// I_lc = max |invariance residual| of the libcint block; bite's own residual must stay below 1e-13 + 1e-11 S. The maximum
// error is reported separately for the blocks on which libcint is self-consistent (I_lc <= 1e-12 S).
// l = 5..8 and an independent check of every class: tests/properties/test_hess_3c_blocks_fd.cpp.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter_hessian.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

// component index in the 45-layout of d^2 / dX_x dY_y (X, Y centre 0..2)
int comp45(int X, int x, int Y, int y) {
  if (X > Y) {
    std::swap(X, Y);
    std::swap(x, y);
  }
  static const int off[3][3] = {{kernel::kH3AA, kernel::kH3AB, kernel::kH3AC},
                                {-1, kernel::kH3BB, kernel::kH3BC},
                                {-1, -1, kernel::kH3CC}};
  if (X != Y) return off[X][Y] + 3 * x + y;
  const int a = std::min(x, y), b = std::max(x, y);
  for (int e = 0; e < 6; ++e)
    if (kernel::kHessComp[e][0] == a && kernel::kHessComp[e][1] == b) return off[X][X] + e;
  return -1;
}

// max over X, x, y, elements of |sum_Y d^2/dX_x dY_y|
double invariance(const Vec& H, std::size_t blk) {
  double m = 0.0;
  for (int X = 0; X < 3; ++X)
    for (int x = 0; x < 3; ++x)
      for (int y = 0; y < 3; ++y)
        for (std::size_t e = 0; e < blk; ++e) {
          double t = 0.0;
          for (int Y = 0; Y < 3; ++Y) t += H[static_cast<std::size_t>(comp45(X, x, Y, y)) * blk + e];
          m = std::max(m, std::abs(t));
        }
  return m;
}

}  // namespace

TEST_CASE("coulomb_3c_hess blocks vs libcint int3c2e_ipip1 / ipvip1 / ip1ip2 / ipip2, la, lb <= 4, lc <= 5") {
  std::mt19937_64 rng(20261212);
  kernel::Workspace ws;
  std::map<std::string, double> worst;
  double worst_ok = 0.0, worst_inv = 0.0;
  int n = 0, nlimited = 0;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? "sph" : "cart";
    for (int la = 0; la <= 4; ++la)
      for (int lb = 0; lb <= 4; ++lb)
        for (int lc = (la + lb) % 2; lc <= 5; lc += 2) {
          const int geom = (la + 2 * lb + lc) % 3;  // 0: three centres, 1: A = B, 2: A = C
          std::vector<Shell> sh = {random_shell(rng, {la, 2, la % 2 + 1}), random_shell(rng, {lb, 2, 1}),
                                   random_shell(rng, {lc, 3, lc == 2 ? 2 : 1})};
          if (geom == 1) sh[1].center = sh[0].center;
          if (geom == 2) sh[2].center = sh[0].center;
          const Basis orb({sh[0], sh[1]}, ang), aux({sh[2]}, ang);
          ref::CintEnv env({&orb, &aux});
          kernel::Workspace::Scope scope(ws);
          const kernel::HessPair hp = kernel::make_hess_pair(orb.shell(0), orb.shell(1), ang, kernel::kHessNeedAll, ws);
          const kernel::ShellPairData c1 = kernel::make_one_centre_data(aux.shell(0), ang, ws);
          const std::size_t blk = static_cast<std::size_t>(kernel::block_dim(orb.shell(0), ang)) *
                                  static_cast<std::size_t>(kernel::block_dim(orb.shell(1), ang)) *
                                  static_cast<std::size_t>(kernel::block_dim(aux.shell(0), ang));
          for (const double omega : {0.0, 0.3, -0.3}) {
            Vec h(kernel::kHess3cNcomp * blk);
            kernel::coulomb_3c_hess(hp, c1, omega, ws, h.data());
            const Vec r = ref::coulomb_3c_hess_block(env, {0, 0}, {0, 1}, {1, 0}, omega);
            REQUIRE(h.size() == r.size());
            double S = 0.0;
            for (double x : r) S = std::max(S, std::abs(x));
            const double ilc = invariance(r, blk), ib = invariance(h, blk);
            double bad = 0.0, dmax = 0.0;
            for (std::size_t i = 0; i < r.size(); ++i) {
              const double d = std::abs(h[i] - r[i]);
              const double tol = 1e-14 + 1e-10 * S + 1e-9 * std::abs(r[i]) + 2.0 * ilc;
              bad = std::max(bad, std::isfinite(d) ? d / tol : 1e300);
              dmax = std::max(dmax, d);
            }
            INFO(tag << " (" << la << lb << "|" << lc << ") geom " << geom << " omega " << omega << ": max|d| / S = "
                     << dmax / S << ", invariance libcint " << ilc / S << ", bite " << ib / S);
            CHECK(S > 0.0);
            CHECK(bad <= 1.0);
            CHECK(ib <= 1e-13 + 1e-11 * S);  // absolute floor: blocks that are tiny through cancellation
            worst_inv = std::max(worst_inv, ib / S);
            if (ilc <= 1e-12 * S) {
              double& w = worst[tag + (geom == 0 ? " separate" : geom == 1 ? " A = B" : " A = C")];
              w = std::max(w, dmax / S);
              worst_ok = std::max(worst_ok, dmax / S);
            } else {
              ++nlimited;
            }
            ++n;
          }
        }
  }
  for (const auto& [k, v] : worst) MESSAGE("(ab|c) second derivatives vs libcint, " << k << ": max|d| / S = " << v);
  MESSAGE(n << " blocks; max|d| / S = " << worst_ok << " where libcint is self-consistent; " << nlimited
            << " blocks limited by the invariance residual of libcint (> 1e-12 S); bite invariance <= " << worst_inv
            << " S");
}
