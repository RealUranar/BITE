// Cartesian -> real spherical harmonic transformation, l = 0..cart2sph_max_l.
//
// Conventions (binding):
//  * Cartesian components of shell l: monomials x^i y^j z^k, i+j+k = l, lexicographic with
//    i from l down to 0 and, within that, j from l-i down to 0 (l=2: xx xy xz yy yz zz).
//  * Spherical components: real solid harmonics S_lm = r^l Y_lm with ORTHONORMAL Y_lm, ordered
//    m = -l..+l; m<0 ~ sin(|m|phi), m>0 ~ cos(m phi) (Condon-Shortley based, as in Helgaker et
//    al. and libcint).  l=1 is therefore ordered (y, z, x).  The factors sqrt(1/4pi) (l=0) and
//    sqrt(3/4pi) (l=1) are INCLUDED here (libcint applies them elsewhere).
//  * C_l has shape (2l+1) x ncart(l), row-major: S_lm = sum_c C_l[m+l][c] * monomial_c.
//  * Agrees with libcint g_trans_cart2sph for l >= 2 in sign and order; values agree to
//    relative ~5e-16 (libcint's printed literals are themselves ~2 ulp off for l >= 5).
#pragma once
#include <cstddef>

namespace gtoint::math {

inline constexpr int cart2sph_max_l = 10;

constexpr int ncart(int l) noexcept { return (l + 1) * (l + 2) / 2; }
constexpr int nsph(int l) noexcept { return 2 * l + 1; }

// Dense row-major (2l+1) x ncart(l) matrix; valid for 0 <= l <= cart2sph_max_l, else nullptr.
const double* cart2sph_matrix(int l) noexcept;

// Sparse form of one spherical row: `count` non-zeros with cartesian column indices and values.
struct Cart2SphRow {
  int count;
  const int* idx;
  const double* val;
};
// Array of nsph(l) rows (row m+l); nullptr for invalid l.
const Cart2SphRow* cart2sph_sparse(int l) noexcept;

// Transform one tensor index. in: [n_outer][ncart(l)][n_inner], out: [n_outer][2l+1][n_inner],
// both row-major and contiguous. in and out must not alias.
void cart2sph_transform(int l, std::size_t n_outer, std::size_t n_inner, const double* in, double* out) noexcept;

// Transform the last (fastest) index. in: [n_outer][ncart(l)], out: [n_outer][2l+1].
void cart2sph_transform_last(int l, std::size_t n_outer, const double* in, double* out) noexcept;

// Two-index block: in [ncart(la)][ncart(lb)] -> out [nsph(la)][nsph(lb)].
// scratch must hold cart2sph_block_scratch_size(la, lb) doubles; none of the buffers may alias.
constexpr std::size_t cart2sph_block_scratch_size(int la, int lb) noexcept {
  return static_cast<std::size_t>(nsph(la)) * static_cast<std::size_t>(ncart(lb));
}
void cart2sph_block(int la, int lb, const double* in, double* out, double* scratch) noexcept;

}  // namespace gtoint::math
