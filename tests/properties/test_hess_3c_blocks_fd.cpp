// Second-derivative (ab|c) blocks (internal kernel::coulomb_3c_hess, S6 piece 3) for l = 5..8, beyond the range
// tested against libcint (tests/ref/test_ref_hess_3c_blocks.cpp): 5-point central differences (h = 1e-3 bohr) of
// the first-derivative blocks of DerivEngine::coulomb (ab|c) [3][3][a][b][c], every centre displaced along every
// axis; all 45 components compared (each mixed one from both sides), |H - H_FD| <= 1e-9 S, S = max |H| of the block.
// Moderate exponents (0.25..4, as tests/common/fd_hessian.hpp) keep the O(h^4) truncation below that.
// Also checked: the translational invariance of the directly computed blocks (sum over the second centre).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "bite/derivatives.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/kernels.hpp"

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

Shell moderate(std::mt19937_64& rng, int l, int nprim, int ncontr) {
  bite::testing::uniform_real_distribution<double> ue(std::log(0.25), std::log(4.0));
  Shell s = random_shell(rng, {l, nprim, ncontr});
  for (double& e : s.exponents) e = std::exp(ue(rng));
  return s;
}

}  // namespace

TEST_CASE("coulomb_3c_hess blocks, l = 5..8: 5-point FD of DerivEngine::coulomb (ab|c)") {
  struct Case {
    int la, lb, lc, geom;  // geom 0: three centres, 1: A = B, 2: A = C
  };
  const Case cases[] = {{5, 0, 0, 0}, {0, 5, 1, 0}, {6, 2, 3, 0}, {7, 1, 0, 1}, {8, 0, 2, 0}, {2, 8, 1, 2},
                        {1, 1, 8, 0}, {3, 2, 7, 1}, {5, 5, 5, 0}, {6, 0, 6, 2}};
  std::mt19937_64 rng(20261213);
  kernel::Workspace ws;
  const double h = 1e-3, step[4] = {-2 * h, -h, h, 2 * h}, wt[4] = {1.0, -8.0, 8.0, -1.0};
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    DerivEngine eng(ang);
    for (const Case& cs : cases) {
      std::vector<Shell> sh = {moderate(rng, cs.la, 2, cs.la % 2 + 1), moderate(rng, cs.lb, 2, 1),
                               moderate(rng, cs.lc, 2, cs.lc % 3 == 1 ? 2 : 1)};
      if (cs.geom == 1) sh[1].center = sh[0].center;
      if (cs.geom == 2) sh[2].center = sh[0].center;
      for (const double omega : {0.0, -0.3}) {
        const Basis b0(sh, ang);
        Vec H;
        std::size_t blk = 0;
        {
          kernel::Workspace::Scope scope(ws);
          const kernel::HessPair hp = kernel::make_hess_pair(b0.shell(0), b0.shell(1), ang, kernel::kHessNeedAll, ws);
          const kernel::ShellPairData c1 = kernel::make_one_centre_data(b0.shell(2), ang, ws);
          blk = static_cast<std::size_t>(kernel::block_dim(b0.shell(0), ang)) *
                static_cast<std::size_t>(kernel::block_dim(b0.shell(1), ang)) *
                static_cast<std::size_t>(kernel::block_dim(b0.shell(2), ang));
          H.resize(kernel::kHess3cNcomp * blk);
          kernel::coulomb_3c_hess(hp, c1, omega, ws, H.data());
        }
        double S = 0.0;
        for (double x : H) S = std::max(S, std::abs(x));
        double err = 0.0;
        for (int Y = 0; Y < 3; ++Y)
          for (int y = 0; y < 3; ++y) {
            Vec F(9 * blk, 0.0);  // d/dY_y of [X][x][blk]
            for (int s = 0; s < 4; ++s) {
              std::vector<Shell> d = sh;
              d[static_cast<std::size_t>(Y)].center[static_cast<std::size_t>(y)] += step[s];
              const Basis bd(d, ang);
              const auto g = eng.coulomb(bd.shell(0), bd.shell(1), bd.shell(2), omega);
              REQUIRE(g.size() == 9 * blk);
              for (std::size_t e = 0; e < 9 * blk; ++e) F[e] += wt[s] * g[e] / (12.0 * h);
            }
            for (int X = 0; X < 3; ++X)
              for (int x = 0; x < 3; ++x) {
                const double* a = H.data() + static_cast<std::size_t>(comp45(X, x, Y, y)) * blk;
                const double* f = F.data() + static_cast<std::size_t>(3 * X + x) * blk;
                for (std::size_t e = 0; e < blk; ++e) err = std::max(err, std::abs(a[e] - f[e]));
              }
          }
        // translational invariance of the direct blocks: sum_Y d^2/dX_x dY_y = 0
        double inv = 0.0;
        for (int X = 0; X < 3; ++X)
          for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y)
              for (std::size_t e = 0; e < blk; ++e) {
                double s = 0.0;
                for (int Y = 0; Y < 3; ++Y) s += H[static_cast<std::size_t>(comp45(X, x, Y, y)) * blk + e];
                inv = std::max(inv, std::abs(s));
              }
        MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") << " (" << cs.la << cs.lb << "|" << cs.lc << ") geom "
                                                             << cs.geom << " omega " << omega << ": max|H - H_FD| / S = "
                                                             << err / S << ", invariance " << inv / S << ", S = " << S);
        CHECK(S > 0.0);
        CHECK(err <= 1e-9 * S);
        CHECK(inv <= 1e-11 * S);
      }
    }
  }
}
