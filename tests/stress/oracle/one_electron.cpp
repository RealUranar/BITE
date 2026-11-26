// ORACLE (tests/stress only): verbatim copy of prototype-v0:src/integrals/one_electron.cpp (git tag prototype-v0),
// namespace gtoint::kernel renamed to gtoint::oracle. Independent generic McMurchie-Davidson reference.
// One-electron integral kernels (overlap, kinetic, nuclear attraction, multipoles) and the shared
// contraction / spherical-transformation helpers declared in kernels.hpp.
//
// Method (McMurchie-Davidson, see md/hermite.hpp):
//  * Overlap-type integrals factorise into 1-D tables
//        D^e_{ij} = int x_A^i x_B^j x_O^e exp(-a x_A^2 - b x_B^2) dx = sum_t E_t^{ij} M^e_t,
//    with the Hermite moments M^e_t = int x_O^e Lambda_t dx, x_O = x - O:
//        M^0_t = delta_{t0} sqrt(pi/p),  M^{e+1}_t = t M^e_{t-1} + X_PO M^e_t + M^e_{t+1}/(2p)
//    (from x_P Lambda_t = Lambda_{t+1}/(2p) + t Lambda_{t-1}); M^e_t = 0 for t > e.
//  * Kinetic: -1/2 d^2/dx^2 [x_B^j e^{-b x_B^2}] = -1/2 [j(j-1) x_B^{j-2} - 2b(2j+1) x_B^j + 4b^2 x_B^{j+2}] e^{..}
//        T^x_{ij} = -1/2 j(j-1) D_{i,j-2} + b(2j+1) D_{ij} - 2b^2 D_{i,j+2}
//    and T = T^x S^y S^z + S^x T^y S^z + S^x S^y T^z.
//  * Nuclear attraction: V = sum_C (-q_C) (2 pi/p) sum_{tuv} E^x_t E^y_u E^z_v R_{tuv}(p, P - C);
//    the R tables of all charges are summed (weighted by -q_C) before the E contraction.
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "oracle/kernels.hpp"
#include "math/cart2sph.hpp"
#include "md/hermite.hpp"

namespace gtoint::oracle {

namespace {

constexpr int kMaxL = 10;
constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;

struct CartPowers {
  int n = 0;
  int i[kMaxCart], j[kMaxCart], k[kMaxCart];
  explicit CartPowers(int l) noexcept {
    for (int a = l; a >= 0; --a)
      for (int b = l - a; b >= 0; --b) {
        i[n] = a;
        j[n] = b;
        k[n] = l - a - b;
        ++n;
      }
  }
};

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("gtoint::kernel: shell angular momentum outside [0, 10]");
}

// D[(e*(la+1) + i)*(lbx+1) + j] for e <= emax, i <= la, j <= lbx; E is the 1-D table for (la, lbx).
// M: scratch of (emax+1)*(emax+2) doubles.
void moment_table_1d(int la, int lbx, int emax, double p, double XPO, const double* E, double* M, double* D) noexcept {
  const int nt = emax + 2;  // M^e_t stored for t <= emax+1 (zero above e)
  std::memset(M, 0, sz((emax + 1) * nt) * sizeof(double));
  M[0] = std::sqrt(md::pi / p);
  const double oo2p = 0.5 / p;
  for (int e = 0; e < emax; ++e) {
    const double* s = M + e * nt;
    double* d = M + (e + 1) * nt;
    for (int t = 0; t <= e + 1; ++t) {
      double v = XPO * s[t];
      if (t > 0) v += t * s[t - 1];
      if (t + 1 <= e) v += oo2p * s[t + 1];
      d[t] = v;
    }
  }
  for (int e = 0; e <= emax; ++e) {
    const double* m = M + e * nt;
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lbx; ++j) {
        const double* et = E + md::e_index(la, lbx, i, j, 0);
        const int tmax = (i + j < e) ? i + j : e;
        double acc = 0.0;
        for (int t = 0; t <= tmax; ++t) acc += et[t] * m[t];
        D[(e * (la + 1) + i) * (lbx + 1) + j] = acc;
      }
  }
}

enum class OneBody { Overlap, Kinetic, Multipole };

// Shared driver for overlap / kinetic / multipole.
void one_body(OneBody kind, const ShellView& a, const ShellView& b, const double* origin, int order, Angular ang,
              Workspace& ws, double* out) {
  check_l(a);
  check_l(b);
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l;
  const int lbx = (kind == OneBody::Kinetic) ? lb + 2 : lb;
  const int emax = (kind == OneBody::Multipole) ? order : 0;
  const int ncomp = (kind == OneBody::Multipole) ? multipole_ncomp(order) : 1;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t contr_size = sz(ncomp) * sz(cart_block_dim(a)) * sz(cart_block_dim(b));

  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));
  double* prim = ws.alloc(sz(ncomp) * sz(nca) * sz(ncb));
  const std::size_t esz = md::e_size(la, lbx);
  double* E = ws.alloc(3 * esz);
  const std::size_t dsz = sz((emax + 1) * (la + 1) * (lbx + 1));
  double* D = ws.alloc(3 * dsz);
  double* M = ws.alloc(sz((emax + 1) * (emax + 2)));

  const CartPowers pa(la), pb(lb);
  // multipole component powers
  CartPowers pm(emax);

  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib];
      const double p = ea + eb;
      md::hermite_e_3d(la, lbx, ea, eb, a.center, b.center, E);
      if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;  // Gaussian product underflows
      for (int d = 0; d < 3; ++d) {
        const double P = (ea * a.center[d] + eb * b.center[d]) / p;
        const double XPO = (kind == OneBody::Multipole) ? P - origin[d] : 0.0;
        moment_table_1d(la, lbx, emax, p, XPO, E + sz(d) * esz, M, D + sz(d) * dsz);
      }
      const double* Dx = D;
      const double* Dy = D + dsz;
      const double* Dz = D + 2 * dsz;
      auto d1 = [&](const double* Dd, int e, int i, int j) noexcept {
        return Dd[(e * (la + 1) + i) * (lbx + 1) + j];
      };
      auto t1 = [&](const double* Dd, int i, int j) noexcept {
        double v = eb * (2 * j + 1) * d1(Dd, 0, i, j) - 2.0 * eb * eb * d1(Dd, 0, i, j + 2);
        if (j >= 2) v -= 0.5 * j * (j - 1) * d1(Dd, 0, i, j - 2);
        return v;
      };

      double* pr = prim;
      for (int c = 0; c < ncomp; ++c) {
        const int ex = pm.i[c], ey = pm.j[c], ez = pm.k[c];
        for (int ca = 0; ca < nca; ++ca)
          for (int cb = 0; cb < ncb; ++cb, ++pr) {
            const int xa = pa.i[ca], ya = pa.j[ca], za = pa.k[ca];
            const int xb = pb.i[cb], yb = pb.j[cb], zb = pb.k[cb];
            if (kind == OneBody::Kinetic) {
              const double sx = d1(Dx, 0, xa, xb), sy = d1(Dy, 0, ya, yb), sz_ = d1(Dz, 0, za, zb);
              *pr = t1(Dx, xa, xb) * sy * sz_ + sx * t1(Dy, ya, yb) * sz_ + sx * sy * t1(Dz, za, zb);
            } else {
              *pr = d1(Dx, ex, xa, xb) * d1(Dy, ey, ya, yb) * d1(Dz, ez, za, zb);
            }
          }
      }
      const ContractionIndex idx[2] = {contraction_index(a, ia), contraction_index(b, ib)};
      accumulate_primitive(ncomp, idx, 1.0, prim, contr);
    }

  const ShellView* sh[2] = {&a, &b};
  finish_block(ncomp, sh, ang, contr, out, ws);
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
  one_body(OneBody::Overlap, a, b, nullptr, 0, ang, ws, out);
}

void kinetic(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double* out) {
  one_body(OneBody::Kinetic, a, b, nullptr, 0, ang, ws, out);
}

void multipole(const ShellView& a, const ShellView& b, const double origin[3], int order, Angular ang,
               Workspace& ws, double* out) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::kernel::multipole: order must be in [0, 4]");
  if (order == 0) {
    one_body(OneBody::Overlap, a, b, nullptr, 0, ang, ws, out);
    return;
  }
  one_body(OneBody::Multipole, a, b, origin, order, ang, ws, out);
}

void nuclear(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
             double* out) {
  check_l(a);
  check_l(b);
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t contr_size = sz(cart_block_dim(a)) * sz(cart_block_dim(b));
  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));
  if (!q.empty()) {
    const int nh = md::nherm(L);
    double* prim = ws.alloc(sz(nca) * sz(ncb));
    const std::size_t esz = md::e_size(la, lb);
    double* E = ws.alloc(3 * esz);
    double* R = ws.alloc(sz(nh));
    double* Rsum = ws.alloc(sz(nh));
    double* scratch = ws.alloc(sz(nh));
    for (int ia = 0; ia < a.nprim; ++ia)
      for (int ib = 0; ib < b.nprim; ++ib) {
        const double ea = a.exps[ia], eb = b.exps[ib];
        const double p = ea + eb;
        md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, E);
        if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;
        double P[3];
        for (int d = 0; d < 3; ++d) P[d] = (ea * a.center[d] + eb * b.center[d]) / p;
        std::memset(Rsum, 0, sz(nh) * sizeof(double));
        for (const PointCharge& c : q) {
          if (c.charge == 0.0) continue;
          const double PC[3] = {P[0] - c.position[0], P[1] - c.position[1], P[2] - c.position[2]};
          md::hermite_r(L, p, PC, 0.0, R, scratch);
          const double w = -c.charge;
          for (int h = 0; h < nh; ++h) Rsum[h] += w * R[h];
        }
        md::hermite_contract_e3_r(la, lb, E, Rsum, prim);
        const ContractionIndex idx[2] = {contraction_index(a, ia), contraction_index(b, ib)};
        accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
      }
  }
  const ShellView* sh[2] = {&a, &b};
  finish_block(1, sh, ang, contr, out, ws);
}

}  // namespace gtoint::oracle
