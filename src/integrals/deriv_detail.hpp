// Assembly machinery shared by the derivative kernels (internal header, see deriv_kernels.hpp).
#pragma once

#include <cstddef>
#include <cstring>
#include <span>

#include "integrals/deriv_kernels.hpp"

namespace gtoint::kernel::deriv {

/// Shape of one derivative block.
struct Spec {
  int n = 2;                  ///< shell indices (2..4)
  int l[4] = {0, 0, 0, 0};
  int ncontr[4] = {1, 1, 1, 1};
  int ncomp = 1;              ///< operator components
  unsigned mask = 0;          ///< selected centres
  bool invariant = true;      ///< operator translation invariant (sum over all centres = 0)
  Angular ang = Angular::Spherical;
};

/// Centre obtained by translational invariance (-1: none): with a translation-invariant operator and all
/// centres selected, the one with the highest l (ties: the last).
inline int invariance_skip(const Spec& s) noexcept {
  const unsigned full = (1u << s.n) - 1u;
  if (!s.invariant || s.mask != full || s.n < 2) return -1;
  int skip = 0;
  for (int i = 1; i < s.n; ++i)
    if (s.l[i] >= s.l[skip]) skip = i;
  return skip;
}

/// Whether centre i is computed directly (selected and not derived by invariance).
inline bool direct(const Spec& s, int i) noexcept { return ((s.mask >> i) & 1u) && invariance_skip(s) != i; }

/// Cartesian index maps of shell l: component c (powers i,j,k) -> index of (powers + e_x) in shell l+1,
/// of (powers - e_x) in shell l-1 (0 if the power is 0), and the power itself; likewise y, z. l <= 9.
struct CartShift {
  int n = 0;
  unsigned char plus[3][66];
  unsigned char minus[3][66];
  unsigned char pw[3][66];
};
const CartShift& cart_shift(int l) noexcept;

/// dst[x][pre][k][c][post] = P[pre][k][plus_x(c)][post] - pw_x(c) M[pre][k][minus_x(c)][post]
/// (x stride xstride; M may be null for l = 0).
void combine(int l, int ncontr, std::size_t pre, std::size_t post, const double* P, const double* M, double* dst,
             std::size_t xstride) noexcept;

/// Cartesian contracted extent of shell index i.
inline std::size_t cdim(const Spec& s, int i) noexcept {
  return static_cast<std::size_t>(s.ncontr[i]) * static_cast<std::size_t>(ncart(s.l[i]));
}

/// Number of doubles of the output block (selected centres, ang of the spec).
std::size_t out_size(const Spec& s) noexcept;

/// Assembles the derivative block (layout of deriv_kernels.hpp) into out.
/// kern(i, sign, buf) must write the CARTESIAN contracted block [ncomp][idx0]...[idx_{n-1}] in which shell
/// index i is replaced by its plus (sign > 0) or minus (sign < 0) auxiliary shell.
template <class K>
void assemble(const Spec& s, Workspace& ws, double* out, K&& kern) {
  Workspace::Scope scope(ws);
  std::size_t total = 1;
  for (int i = 0; i < s.n; ++i) total *= cdim(s, i);
  int sel[4] = {0, 0, 0, 0}, nsel = 0;
  for (int i = 0; i < s.n; ++i)
    if ((s.mask >> i) & 1u) sel[nsel++] = i;
  if (nsel == 0) return;
  const int skip = invariance_skip(s);
  const std::size_t blk = static_cast<std::size_t>(s.ncomp) * total;  // one xyz component of one centre
  const std::size_t per_centre = 3 * blk;
  double* cart = s.ang == Angular::Cartesian ? out : ws.alloc(static_cast<std::size_t>(nsel) * per_centre);
  int pskip = -1;
  for (int p = 0; p < nsel; ++p) {
    const int i = sel[p];
    if (i == skip) {
      pskip = p;
      continue;
    }
    Workspace::Scope inner(ws);
    std::size_t pre = static_cast<std::size_t>(s.ncomp), post = 1;
    for (int j = 0; j < i; ++j) pre *= cdim(s, j);
    for (int j = i + 1; j < s.n; ++j) post *= cdim(s, j);
    const std::size_t nk = static_cast<std::size_t>(s.ncontr[i]);
    double* P = ws.alloc(pre * nk * static_cast<std::size_t>(ncart(s.l[i] + 1)) * post);
    kern(i, +1, P);
    double* M = nullptr;
    if (s.l[i] > 0) {
      M = ws.alloc(pre * nk * static_cast<std::size_t>(ncart(s.l[i] - 1)) * post);
      kern(i, -1, M);
    }
    combine(s.l[i], s.ncontr[i], pre, post, P, M, cart + static_cast<std::size_t>(p) * per_centre, blk);
  }
  if (pskip >= 0) {
    double* d = cart + static_cast<std::size_t>(pskip) * per_centre;
    std::memset(d, 0, per_centre * sizeof(double));
    for (int p = 0; p < nsel; ++p) {
      if (p == pskip) continue;
      const double* src = cart + static_cast<std::size_t>(p) * per_centre;
      for (std::size_t q = 0; q < per_centre; ++q) d[q] -= src[q];
    }
  }
  if (s.ang == Angular::Spherical)
    cart_to_sph(nsel * 3 * s.ncomp, std::span<const int>(s.l, static_cast<std::size_t>(s.n)),
                std::span<const int>(s.ncontr, static_cast<std::size_t>(s.n)), cart, out, ws);
}

/// plus / minus auxiliary of a DerivShell
inline const ShellView& aux(const DerivShell& d, int sign) noexcept { return sign > 0 ? d.plus : d.minus; }

}  // namespace gtoint::kernel::deriv
