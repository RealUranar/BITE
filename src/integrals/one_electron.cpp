// One-electron integral kernels (overlap, kinetic, nuclear attraction, multipoles) and the shared
// contraction / spherical-transformation helpers declared in kernels.hpp.
//
// Methods:
//  * Overlap, kinetic energy, multipoles: Gauss-Hermite quadrature of the 1-D factors about the
//    pair centre P, SIMD over primitive pairs: one_body_gh.cpp (formulas there).
//  * Nuclear attraction (McMurchie-Davidson, see md/hermite.hpp):
//    V = sum_C (-q_C) (2 pi/p) sum_{tuv} E^x_t E^y_u E^z_v R_{tuv}(p, P - C); the R tables of all
//    charges are summed (weighted by -q_C) before the E contraction (nuclear_batch.cpp).
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "integrals/kernels.hpp"
#include "math/cart2sph.hpp"

namespace gtoint::kernel {

namespace {

constexpr int kMaxL = 10;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("gtoint::kernel: shell angular momentum outside [0, 10]");
}

// odometer-free recursive accumulation over shell indices
struct AccCtx {
  int n;
  const ContractionIndex* idx;
  std::size_t cstride[4];  // contracted-block stride of index d (per unit of c_d)
  std::size_t pstride[4];  // primitive-block stride of index d
};

void acc_cart(const AccCtx& ctx, int d, double w, const double* prim, double* contr) noexcept {
  const int nc = ctx.idx[d].ncart;
  if (d == ctx.n - 1) {
    for (int c = 0; c < nc; ++c) contr[c] += w * prim[c];
    return;
  }
  for (int c = 0; c < nc; ++c)
    acc_cart(ctx, d + 1, w, prim + sz(c) * ctx.pstride[d], contr + sz(c) * ctx.cstride[d]);
}

void acc_contr(const AccCtx& ctx, int d, double w, std::size_t off, const double* prim, double* contr) noexcept {
  if (d == ctx.n) {
    acc_cart(ctx, 0, w, prim, contr + off);
    return;
  }
  const ContractionIndex& ci = ctx.idx[d];
  for (int k = 0; k < ci.ncontr; ++k) {
    const double wk = ci.w[sz(k) * sz(ci.stride)];
    if (wk == 0.0) continue;
    acc_contr(ctx, d + 1, w * wk, off + sz(k) * sz(ci.ncart) * ctx.cstride[d], prim, contr);
  }
}

}  // namespace

// ---- shared helpers -------------------------------------------------------------------------

void accumulate_primitive(int ncomp, std::span<const ContractionIndex> idx, double scale, const double* prim,
                          double* contr) noexcept {
  AccCtx ctx{};
  ctx.n = static_cast<int>(idx.size());
  ctx.idx = idx.data();
  std::size_t cs = 1, ps = 1;
  for (int d = ctx.n - 1; d >= 0; --d) {
    ctx.cstride[d] = cs;
    ctx.pstride[d] = ps;
    cs *= sz(idx[sz(d)].ncart) * sz(idx[sz(d)].ncontr);
    ps *= sz(idx[sz(d)].ncart);
  }
  for (int c = 0; c < ncomp; ++c) acc_contr(ctx, 0, scale, 0, prim + sz(c) * ps, contr + sz(c) * cs);
}

void cart_to_sph(int ncomp, std::span<const int> l, std::span<const int> ncontr, const double* in, double* out,
                 Workspace& ws) {
  const int n = static_cast<int>(l.size());
  Workspace::Scope scope(ws);
  // size of the largest intermediate: indices < d spherical, >= d cartesian
  std::size_t maxsz = 0;
  for (int d = 1; d < n; ++d) {
    std::size_t s = sz(ncomp);
    for (int e = 0; e < n; ++e) s *= sz(ncontr[sz(e)]) * sz(e < d ? nsph(l[sz(e)]) : ncart(l[sz(e)]));
    if (s > maxsz) maxsz = s;
  }
  double* buf[2] = {nullptr, nullptr};
  if (n > 1) buf[0] = ws.alloc(maxsz);
  if (n > 2) buf[1] = ws.alloc(maxsz);
  const double* src = in;
  for (int d = 0; d < n; ++d) {
    std::size_t outer = sz(ncomp), inner = 1;
    for (int e = 0; e < d; ++e) outer *= sz(ncontr[sz(e)]) * sz(nsph(l[sz(e)]));
    outer *= sz(ncontr[sz(d)]);
    for (int e = d + 1; e < n; ++e) inner *= sz(ncontr[sz(e)]) * sz(ncart(l[sz(e)]));
    double* dst = (d == n - 1) ? out : buf[d % 2];
    math::cart2sph_transform(l[sz(d)], outer, inner, src, dst);
    src = dst;
  }
}

void cart_to_sph_2(int ncomp, const ShellView& a, const ShellView& b, const double* in, double* out, Workspace& ws) {
  const int l[2] = {a.l, b.l}, k[2] = {a.ncontr, b.ncontr};
  cart_to_sph(ncomp, l, k, in, out, ws);
}
void cart_to_sph_3(int ncomp, const ShellView& a, const ShellView& b, const ShellView& c, const double* in,
                   double* out, Workspace& ws) {
  const int l[3] = {a.l, b.l, c.l}, k[3] = {a.ncontr, b.ncontr, c.ncontr};
  cart_to_sph(ncomp, l, k, in, out, ws);
}
void cart_to_sph_4(int ncomp, const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d,
                   const double* in, double* out, Workspace& ws) {
  const int l[4] = {a.l, b.l, c.l, d.l}, k[4] = {a.ncontr, b.ncontr, c.ncontr, d.ncontr};
  cart_to_sph(ncomp, l, k, in, out, ws);
}

void finish_block(int ncomp, std::span<const ShellView* const> shells, Angular ang, const double* cart,
                  double* out, Workspace& ws) {
  if (ang == Angular::Cartesian) {
    if (cart != out) {
      std::size_t s = sz(ncomp);
      for (const ShellView* v : shells) s *= sz(cart_block_dim(*v));
      std::memcpy(out, cart, s * sizeof(double));
    }
    return;
  }
  int l[4], k[4];
  const std::size_t n = shells.size();
  for (std::size_t d = 0; d < n; ++d) {
    l[d] = shells[d]->l;
    k[d] = shells[d]->ncontr;
  }
  cart_to_sph(ncomp, std::span<const int>(l, n), std::span<const int>(k, n), cart, out, ws);
}

// ---- kernels --------------------------------------------------------------------------------

void overlap(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  one_body_gh(0, a, b, nullptr, 0, ang, ws, out);
}

void kinetic(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  one_body_gh(1, a, b, nullptr, 0, ang, ws, out);
}

void multipole(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
               Workspace& ws, double* out) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::kernel::multipole: order must be in [0, 4]");
  if (order == 0) {
    one_body_gh(0, a, b, nullptr, 0, ang, ws, out);
    return;
  }
  one_body_gh(2, a, b, origin, order, ang, ws, out);
}

// Batched over the point charges (SIMD across charges, charge-weighted Hermite integrals summed
// before the Hermite->cartesian contraction): implemented in nuclear_batch.cpp.
void nuclear_batched(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                     Workspace& ws, double* out);

void nuclear(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
             double* out) {
  check_l(a);
  check_l(b);
  nuclear_batched(a, b, q, ang, ws, out);
}

}  // namespace gtoint::kernel
