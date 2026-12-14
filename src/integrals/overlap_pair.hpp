// Shell-pair data for overlap-type integrals (three-centre overlap int a b c) and the Gauss-Hermite
// helpers shared by the overlap-type kernels (internal header).
//
// OverlapPairData holds the primitive pairs of shells (a, b) that the three-centre overlap needs,
// built once and reused for every third shell c (the drivers loop over all auxiliary shells of a
// pair; make_shell_pair_data's Hermite matrices are not needed here and cost more to build):
//   * primitive pairs (ia, ib) with a non-zero coefficient product and a non-underflowing Gaussian
//     product factor K = exp(-mu |AB|^2), in SoA arrays: p = a + b, K, P - A, P - B (per direction)
//     computed from the centre difference (X_PA = -(b/p) X_AB, X_PB = (a/p) X_AB: no cancellation
//     with absolute coordinates), the coefficient products w[k][ka*ncontr_b + kb] of all contractions;
//   * NO relative screening at pair level: for overlap integrals the third Gaussian can make a pair
//     with a tiny K dominate (a tight third function sitting on A removes the a-dependence of the
//     three-centre exponent), so negligible primitive TRIPLES are screened in the kernel instead.
// Arrays live in the Workspace passed to the builder (same ownership rules as ShellPairData,
// integrals/pair_data.hpp); OverlapPairData is a trivially copyable view.
//
// Gauss-Hermite evaluation (md/gauss_hermite.hpp). A 1-D overlap-type integral of a polynomial
// q(x) times the product Gaussian exp(-s (x - W)^2) is evaluated as
//     int q(x) exp(-s (x-W)^2) dx = sqrt(pi/s) sum_n w_n q(W + r_n / sqrt(s)),
// exact for deg q <= 2N - 1, with q a product of factors (x - X)^e evaluated directly at the nodes.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "integrals/workspace.hpp"
#include "md/gauss_hermite.hpp"

namespace bite::kernel {

struct OverlapPairData {
  int la = 0, lb = 0;
  int ncontr_a = 1, ncontr_b = 1;
  Angular ang = Angular::Spherical;
  double A[3] = {0, 0, 0};
  double B[3] = {0, 0, 0};
  int nprim = 0;                 ///< stored primitive pairs
  int nprim_pad = 0;             ///< nprim rounded up to a multiple of 8; entries beyond nprim are
                                 ///< zero-weight padding (p = 1, K = 0, PA = PB = 0, w = wmax = 0)
  int stride = 0;                ///< stride of the direction arrays PA / PB (>= nprim_pad)
  const double* p = nullptr;     ///< a + b                                     [nprim_pad]
  const double* K = nullptr;     ///< exp(-mu |AB|^2)                           [nprim_pad]
  const double* PA = nullptr;    ///< P - A: x array, y array, z array          [3][stride]
  const double* PB = nullptr;    ///< P - B                                     [3][stride]
  const double* w = nullptr;     ///< coef_a[ka] * coef_b[kb]  [nprim_pad][ncontr_a * ncontr_b]
  const double* wmax = nullptr;  ///< max |w| over the contractions             [nprim_pad]
};

/// Builds the overlap pair data of shells (a, b) for output type ang. Arrays come from ws.
/// Throws std::invalid_argument for l outside [0, 10].
OverlapPairData make_overlap_pair_data(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws);

/// Overlap (kind 0), kinetic energy (kind 1) and multipole (kind 2, order 0..4, origin) shell block
/// by Gauss-Hermite quadrature (one_body_gh.cpp); contract and layout of kernel::overlap / kinetic /
/// multipole (kernels.hpp), which forward to it. Kind 3: d/dA of the overlap, out[3][a][b] (x, y, z;
/// kernel::overlap_deriv). Kinds 4 / 5: d2/dA_u dA_v of the overlap / kinetic energy, out[6][a][b] with
/// (u, v) = xx, xy, xz, yy, yz, zz (kernel::overlap_hess / kinetic_hess).
void one_body_gh(int kind, const ShellView& a, const ShellView& b, const double* origin, int order, Angular ang,
                 Workspace& ws, double* out);

namespace gh {

/// Nodes / normalised weights of the n-node Gauss-Hermite rule (1 <= n <= md::gh_max_nodes).
inline const double* nodes(int n) noexcept { return md::gh_nodes + md::gh_offset(n); }
inline const double* weights(int n) noexcept { return md::gh_weights + md::gh_offset(n); }
/// Nodes needed for an exact integral of a polynomial of degree `deg`.
constexpr int nodes_for_degree(int deg) noexcept { return deg / 2 + 1; }

/// Cartesian component powers of shell l (lexicographic order, bite/basis.hpp), l <= 10.
struct CartPowers {
  int n;
  unsigned char i[66], j[66], k[66];
};
const CartPowers& cart_powers(int l) noexcept;

}  // namespace gh

}  // namespace bite::kernel
