// Second-derivative (ab|cd) blocks (internal kernel::coulomb_4c_hess, S6 piece 14) vs libcint int2e_ipip1 (AA, and
// BB, CC, DD from permuted shells), int2e_ipvip1 (AB, CD), int2e_ip1ip2 (AC, AD, BC, BD)
// (reference/libcint_adapter_hessian.hpp). Every one of the 78 components is computed directly on both sides.
// Random contracted shells (general contractions, exponents 0.08..60), every class with la, lb, lc, ld <= 3,
// spherical and cartesian; per class one omega (0 / erf 0.3 / erfc 0.3 in turn) and one geometry (four centres,
// A = B, C = D, A = C, all on one point in turn).
//
// Criterion as tests/ref/test_ref_hess_3c_blocks.cpp (libcint's own invariance residual I_lc enters the tolerance),
// element-wise:   |bite - libcint| <= 1e-14 + 1e-10 S + 1e-9 |ref| + 2 I_lc,   S = max |ref| of the block;
// bite's own residual (sum over the second centre) must stay below 1e-13 + 1e-11 S. The maximum error is reported
// separately for the blocks on which libcint is self-consistent (I_lc <= 1e-12 S).
// l = 4..8 and an independent check of every class: tests/properties/test_hess_4c_blocks_fd.cpp.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "integrals/hess_4c.hpp"
#include "integrals/kernels.hpp"
#include "libcint_adapter_hessian.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

// component index in the 78-layout of d^2 / dX_x dY_y (X, Y centre 0..3)
int comp78(int X, int x, int Y, int y) {
  if (X > Y) {
    std::swap(X, Y);
    std::swap(x, y);
  }
  if (X != Y) return kernel::kHess4cOff[X][Y] + 3 * x + y;
  return kernel::kHess4cOff[X][X] + kernel::kHessSym[x][y];
}

// max over X, x, y, elements of |sum_Y d^2/dX_x dY_y|
double invariance(const Vec& H, std::size_t blk) {
  double m = 0.0;
  for (int X = 0; X < 4; ++X)
    for (int x = 0; x < 3; ++x)
      for (int y = 0; y < 3; ++y)
        for (std::size_t e = 0; e < blk; ++e) {
          double t = 0.0;
          for (int Y = 0; Y < 4; ++Y) t += H[static_cast<std::size_t>(comp78(X, x, Y, y)) * blk + e];
          m = std::max(m, std::abs(t));
        }
  return m;
}

}  // namespace

TEST_CASE("coulomb_4c_hess blocks vs libcint int2e_ipip1 / ipvip1 / ip1ip2, la, lb, lc, ld <= 3") {
  std::mt19937_64 rng(20261217);
  kernel::Workspace ws;
  std::map<std::string, double> worst;
  double worst_ok = 0.0, worst_inv = 0.0, worst_tiny = 0.0;
  int n = 0, nlimited = 0, cls = 0, nzero = 0, ntiny = 0;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? "sph" : "cart";
    for (int la = 0; la <= 3; ++la)
      for (int lb = 0; lb <= 3; ++lb)
        for (int lc = 0; lc <= 3; ++lc)
          for (int ld = 0; ld <= 3; ++ld, ++cls) {
            const int geom = cls % 4;  // 0: four centres, 1: A = B, 2: C = D, 3: A = C (and B = D for half of them)
            const double omega = cls % 3 == 0 ? 0.0 : (cls % 3 == 1 ? 0.3 : -0.3);
            std::vector<Shell> sh = {random_shell(rng, {la, 2, la % 2 + 1}), random_shell(rng, {lb, 2, 1}),
                                     random_shell(rng, {lc, 1, 1}), random_shell(rng, {ld, 2, ld == 2 ? 2 : 1})};
            if (geom == 1) sh[1].center = sh[0].center;
            if (geom == 2) sh[3].center = sh[2].center;
            if (geom == 3) {
              sh[2].center = sh[0].center;
              if (cls % 8 == 3) sh[3].center = sh[1].center;
            }
            const Basis orb(sh, ang);
            ref::CintEnv env({&orb});
            kernel::Workspace::Scope scope(ws);
            const unsigned need = kernel::kHessNeedD1 | kernel::kHessNeedD2;
            const kernel::HessPair ab = kernel::make_hess_pair(orb.shell(0), orb.shell(1), ang, need, ws);
            const kernel::HessPair cd = kernel::make_hess_pair(orb.shell(2), orb.shell(3), ang, need, ws);
            std::size_t blk = 1;
            for (std::size_t s = 0; s < 4; ++s) blk *= static_cast<std::size_t>(kernel::block_dim(orb.shell(s), ang));
            Vec h(kernel::kHess4cNcomp * blk);
            kernel::coulomb_4c_hess(ab, cd, omega, ws, h.data());
            const Vec r = ref::coulomb_4c_hess_block(env, {0, 0}, {0, 1}, {0, 2}, {0, 3}, omega);
            REQUIRE(h.size() == r.size());
            double S = 0.0, Sb = 0.0;
            for (double x : r) S = std::max(S, std::abs(x));
            for (double x : h) Sb = std::max(Sb, std::abs(x));
            if (S == 0.0) {
              // libcint drops primitive pairs below its exponential cutoff (default exp(-60) on the pair prefactor
              // exp(-ab/(a+b) |AB|^2) times coefficients): a block of only such pairs is exactly zero there and
              // negligible here
              INFO(tag << " (" << la << lb << "|" << lc << ld << ") geom " << geom << ": libcint block zero, bite max "
                       << Sb);
              CHECK(Sb <= 1e-20);
              ++nzero;
              continue;
            }
            const double ilc = invariance(r, blk), ib = invariance(h, blk);
            double bad = 0.0, dmax = 0.0;
            for (std::size_t i = 0; i < r.size(); ++i) {
              const double d = std::abs(h[i] - r[i]);
              const double tol = 1e-14 + 1e-10 * S + 1e-9 * std::abs(r[i]) + 2.0 * ilc;
              bad = std::max(bad, std::isfinite(d) ? d / tol : 1e300);
              dmax = std::max(dmax, d);
            }
            INFO(tag << " (" << la << lb << "|" << lc << ld << ") geom " << geom << " omega " << omega
                     << ": max|d| / S = " << dmax / S << ", invariance libcint " << ilc / S << ", bite " << ib / S);
            CHECK(S > 0.0);
            CHECK(bad <= 1.0);
            CHECK(ib <= 1e-13 + 1e-11 * S);
            ++n;
            if (S < 1e-6) {
              // tiny block: the absolute floor 1e-14 of the tolerance dominates, relative figures say nothing
              worst_tiny = std::max(worst_tiny, dmax);
              ++ntiny;
              continue;
            }
            worst_inv = std::max(worst_inv, ib / S);
            if (ilc <= 1e-12 * S) {
              static const char* gname[4] = {" four centres", " A = B", " C = D", " A = C"};
              double& w = worst[tag + gname[geom]];
              w = std::max(w, dmax / S);
              worst_ok = std::max(worst_ok, dmax / S);
            } else {
              ++nlimited;
            }
          }
  }
  for (const auto& [k, v] : worst) MESSAGE("(ab|cd) second derivatives vs libcint, " << k << ": max|d| / S = " << v);
  MESSAGE(n << " blocks; max|d| / S = " << worst_ok << " where libcint is self-consistent; " << nlimited
            << " blocks limited by the invariance residual of libcint (> 1e-12 S); bite invariance <= " << worst_inv
            << " S; " << nzero << " blocks zero in libcint (below its cutoff); " << ntiny
            << " blocks with max|libcint| < 1e-6: max|d| = " << worst_tiny);
  CHECK(nzero <= n / 20);
}
