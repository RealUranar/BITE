// Fused pnucp kernel (integrals/pnucp_kernel.cpp) against the previous path drv::pnucp_v0 (four nuclear() blocks of
// auxiliary l+-1 shells per pair): one random shell per l = 0..9 (own centre each), uncontracted and contracted, three
// random charges, so every
// (la, lb) pair with la, lb <= 9 is covered; agreement relative 1e-12 of max|W|, exact symmetry, bit-identical threads.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "common/geometry.hpp"
#include "common/random_shells.hpp"
#include "bite/relativistic.hpp"

namespace bite::drv {
void pnucp_v0(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt);
}

using namespace bite;
using namespace bite::testing;

TEST_CASE("pnucp fused kernel against pnucp_v0: l = 0..9, contracted, symmetry, 1/2/3/8 threads") {
  std::mt19937_64 rng(77);
  std::uniform_real_distribution<double> uq(0.5, 3.0);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    std::vector<Shell> sh;
    for (int l = 0; l <= 9; ++l) sh.push_back(random_shell(rng, l, l % 3 == 0 ? 3 : 1, l % 2 == 0 ? 2 : 1));
    std::vector<PointCharge> q;
    for (int i = 0; i < 3; ++i) q.push_back({uq(rng), random_vec(rng, 2.5)});
    const Basis b(sh, ang);
    const std::size_t n = b.nbf();
    const std::vector<double> w = pnucp(b, q, ExecOptions{.nthreads = 1});
    std::vector<double> w0(n * n);
    drv::pnucp_v0(b, q, w0.data(), ExecOptions{.nthreads = 1});
    double scale = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
      scale = std::max(scale, std::abs(w0[i]));
      worst = std::max(worst, std::abs(w[i] - w0[i]));
    }
    MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") <<": max|new - v0| / max|W| = " << worst / scale);
    CHECK(scale > 0.0);
    CHECK(worst <= 1e-12 * scale);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) CHECK(w[i * n + j] == w[j * n + i]);
    for (int nt : {2, 3, 8}) CHECK(pnucp(b, q, ExecOptions{.nthreads = nt}) == w);
  }
}
