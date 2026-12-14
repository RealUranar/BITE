// Second-derivative (ab|cd) blocks (internal kernel::coulomb_4c_hess, S6 piece 14) for l = 4..8, beyond the range
// tested against libcint (tests/ref/test_ref_hess_4c_blocks.cpp): 5-point central differences (h = 1e-3 bohr) of
// the first-derivative blocks of DerivEngine::coulomb (ab|cd) [4][3][a][b][c][d], every centre displaced along every
// axis; all 78 components compared (each mixed one from both sides), |H - H_FD| <= 1e-9 S, S = max |H| of the block.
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
#include "integrals/hess_4c.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

int comp78(int X, int x, int Y, int y) {
  if (X > Y) {
    std::swap(X, Y);
    std::swap(x, y);
  }
  if (X != Y) return kernel::kHess4cOff[X][Y] + 3 * x + y;
  return kernel::kHess4cOff[X][X] + kernel::kHessSym[x][y];
}

Shell moderate(std::mt19937_64& rng, int l, int nprim, int ncontr) {
  bite::testing::uniform_real_distribution<double> ue(std::log(0.25), std::log(4.0));
  Shell s = random_shell(rng, {l, nprim, ncontr});
  for (double& e : s.exponents) e = std::exp(ue(rng));
  return s;
}

}  // namespace

TEST_CASE("coulomb_4c_hess blocks, l = 4..8: 5-point FD of DerivEngine::coulomb (ab|cd)") {
  struct Case {
    int la, lb, lc, ld, geom;  // geom 0: four centres, 1: A = B, 2: A = C
  };
  const Case cases[] = {{4, 0, 0, 0, 0}, {0, 1, 5, 0, 0}, {6, 0, 1, 0, 1}, {0, 0, 2, 7, 2},
                        {8, 0, 0, 1, 0}, {1, 4, 2, 3, 2}, {0, 8, 0, 0, 1}, {5, 1, 0, 4, 0}};
  std::mt19937_64 rng(20261218);
  kernel::Workspace ws;
  const double h = 1e-3, step[4] = {-2 * h, -h, h, 2 * h}, wt[4] = {1.0, -8.0, 8.0, -1.0};
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    DerivEngine eng(ang);
    for (const Case& cs : cases) {
      std::vector<Shell> sh = {moderate(rng, cs.la, 2, cs.la % 2 + 1), moderate(rng, cs.lb, 1, 1),
                               moderate(rng, cs.lc, 2, 1), moderate(rng, cs.ld, 1, cs.ld == 2 ? 2 : 1)};
      if (cs.geom == 1) sh[1].center = sh[0].center;
      if (cs.geom == 2) sh[2].center = sh[0].center;
      const double omega = (cs.la + cs.lc) % 2 == 0 ? 0.0 : -0.3;
      const Basis b0(sh, ang);
      Vec H;
      std::size_t blk = 1;
      for (std::size_t s = 0; s < 4; ++s) blk *= static_cast<std::size_t>(kernel::block_dim(b0.shell(s), ang));
      {
        kernel::Workspace::Scope scope(ws);
        const unsigned need = kernel::kHessNeedD1 | kernel::kHessNeedD2;
        const kernel::HessPair ab = kernel::make_hess_pair(b0.shell(0), b0.shell(1), ang, need, ws);
        const kernel::HessPair cd = kernel::make_hess_pair(b0.shell(2), b0.shell(3), ang, need, ws);
        H.resize(kernel::kHess4cNcomp * blk);
        kernel::coulomb_4c_hess(ab, cd, omega, ws, H.data());
      }
      double S = 0.0;
      for (double x : H) S = std::max(S, std::abs(x));
      double err = 0.0;
      for (int Y = 0; Y < 4; ++Y)
        for (int y = 0; y < 3; ++y) {
          Vec F(12 * blk, 0.0);  // d/dY_y of [X][x][blk]
          for (int s = 0; s < 4; ++s) {
            std::vector<Shell> d = sh;
            d[static_cast<std::size_t>(Y)].center[static_cast<std::size_t>(y)] += step[s];
            const Basis bd(d, ang);
            const auto g = eng.coulomb(bd.shell(0), bd.shell(1), bd.shell(2), bd.shell(3), omega);
            REQUIRE(g.size() == 12 * blk);
            for (std::size_t e = 0; e < 12 * blk; ++e) F[e] += wt[s] * g[e] / (12.0 * h);
          }
          for (int X = 0; X < 4; ++X)
            for (int x = 0; x < 3; ++x) {
              const double* a = H.data() + static_cast<std::size_t>(comp78(X, x, Y, y)) * blk;
              const double* f = F.data() + static_cast<std::size_t>(3 * X + x) * blk;
              for (std::size_t e = 0; e < blk; ++e) err = std::max(err, std::abs(a[e] - f[e]));
            }
        }
      double inv = 0.0;
      for (int X = 0; X < 4; ++X)
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y)
            for (std::size_t e = 0; e < blk; ++e) {
              double s = 0.0;
              for (int Y = 0; Y < 4; ++Y) s += H[static_cast<std::size_t>(comp78(X, x, Y, y)) * blk + e];
              inv = std::max(inv, std::abs(s));
            }
      MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart")
              << " (" << cs.la << cs.lb << "|" << cs.lc << cs.ld << ") geom " << cs.geom << " omega " << omega
              << ": max|H - H_FD| / S = " << err / S << ", invariance " << inv / S << ", S = " << S);
      CHECK(S > 0.0);
      CHECK(err <= 1e-9 * S);
      CHECK(inv <= 1e-11 * S);
    }
  }
}
