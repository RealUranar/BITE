// ORACLE (tests/stress only): verbatim copy of prototype-v0:src/integrals/overlap_3c.cpp (git tag prototype-v0),
// namespace gtoint::kernel renamed to gtoint::oracle. Independent generic McMurchie-Davidson reference.
// Three-centre overlap  int a(r) b(r) c(r) dr  (McMurchie-Davidson formulation).
//
// Derivation (1-D; the 3-D integral is the product of x, y, z factors):
//   * Expand the bra pair at P (md/hermite.hpp):  G_i(x;a,A) G_j(x;b,B) = sum_t E_t^{ij} Lambda_t(x;p,P),
//     p = a + b, the Gaussian-product prefactor exp(-mu X_AB^2) inside E.
//   * Expand the third function at its own centre (one-centre expansion, b = 0):
//         G_k(x;c,C) = sum_{t'} F_{t'}^{k} Lambda_{t'}(x;c,C),   F_{t'}^k = 0 unless t' <= k, t' = k (mod 2).
//   * Hermite Gaussians are derivatives with respect to their centres, so
//         int Lambda_t(x;p,P) Lambda_{t'}(x;c,C) dx = (d/dP)^t (d/dC)^{t'} int exp(-p x_P^2 - c x_C^2) dx
//                                                  = (d/dP)^t (d/dC)^{t'} sqrt(pi/(p+c)) exp(-alpha X^2)
//     with X = P - C, alpha = p c/(p + c). Since d/dC = -d/dX and d/dP = d/dX:
//         = (-1)^{t'} sqrt(pi/(p+c)) f_{t+t'}(X),     f_n(X) = (d/dX)^n exp(-alpha X^2),
//     and f obeys  f_0 = exp(-alpha X^2),  f_{n+1} = -2 alpha (X f_n + n f_{n-1}).
//     (f_n = (-sqrt(alpha))^n H_n(sqrt(alpha) X) exp(-alpha X^2); the 1-D analogue of R_{tuv}.)
//   * Hence, with (-1)^{t'} = (-1)^k on all non-zero terms of the one-centre expansion,
//         S^x_{ijk} = sqrt(pi/(p+c)) sum_t E_t^{ij} G_t^k,   G_t^k = (-1)^k sum_{t'} F_{t'}^k f_{t+t'}(X)
//     and  int a b c = S^x S^y S^z  per cartesian component triple; the three sqrt(pi/(p+c)) factors
//     are applied together as (pi/(p+c))^(3/2) during contraction.
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "oracle/kernels.hpp"
#include "md/hermite.hpp"

namespace gtoint::oracle {

namespace {

constexpr int kMaxL = 10;
constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL)
    throw std::invalid_argument("gtoint::kernel: shell angular momentum outside [0, 10]");
}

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

// 1-D table S[(i*(lb+1) + j)*(lc+1) + k] WITHOUT the factor sqrt(pi/(p+c)) (formulas above).
// Eab: 1-D pair table (la, lb); Fc: 1-D one-centre table (lc, 0); X = P - C.
// f: scratch of la+lb+lc+1 doubles, G: scratch of (la+lb+1)*(lc+1) doubles.
void overlap3_1d(int la, int lb, int lc, const double* Eab, const double* Fc, double alpha, double X, double* f,
                 double* G, double* S) noexcept {
  const int Lab = la + lb, n = Lab + lc;
  f[0] = std::exp(-alpha * X * X);
  if (n >= 1) f[1] = -2.0 * alpha * X * f[0];
  for (int m = 1; m < n; ++m) f[m + 1] = -2.0 * alpha * (X * f[m] + m * f[m - 1]);
  for (int t = 0; t <= Lab; ++t)
    for (int k = 0; k <= lc; ++k) {
      const double* fk = Fc + k * (lc + 1);
      double acc = 0.0;
      for (int t2 = k & 1; t2 <= k; t2 += 2) acc += fk[t2] * f[t + t2];
      G[t * (lc + 1) + k] = (k & 1) ? -acc : acc;
    }
  for (int i = 0; i <= la; ++i)
    for (int j = 0; j <= lb; ++j) {
      const double* e = Eab + md::e_index(la, lb, i, j, 0);
      double* s = S + (i * (lb + 1) + j) * (lc + 1);
      for (int k = 0; k <= lc; ++k) {
        double acc = 0.0;
        for (int t = 0; t <= i + j; ++t) acc += e[t] * G[t * (lc + 1) + k];
        s[k] = acc;
      }
    }
}

}  // namespace

void overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, Workspace& ws,
                double* out) {
  check_l(a);
  check_l(b);
  check_l(c);
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, lc = c.l;
  const int nca = ncart(la), ncb = ncart(lb), ncc = ncart(lc);
  const std::size_t contr_size = sz(cart_block_dim(a)) * sz(cart_block_dim(b)) * sz(cart_block_dim(c));
  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));

  const std::size_t esab = md::e_size(la, lb), esc = md::e_size(lc, 0);
  const std::size_t ssz = sz((la + 1) * (lb + 1) * (lc + 1));
  double* Eab = ws.alloc(3 * esab);
  double* Fc = ws.alloc(sz(c.nprim) * 3 * esc);
  double* f = ws.alloc(sz(la + lb + lc + 1));
  double* G = ws.alloc(sz((la + lb + 1) * (lc + 1)));
  double* S = ws.alloc(3 * ssz);
  double* prim = ws.alloc(sz(nca) * sz(ncb) * sz(ncc));

  for (int ic = 0; ic < c.nprim; ++ic)
    md::hermite_e_3d(lc, 0, c.exps[ic], 0.0, c.center, c.center, Fc + sz(ic) * 3 * esc);

  const CartPowers pa(la), pb(lb), pc(lc);
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib], p = ea + eb;
      md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, Eab);
      if (Eab[0] * Eab[esab] * Eab[2 * esab] == 0.0) continue;  // Gaussian product underflows: exact 0
      double P[3];
      for (int d = 0; d < 3; ++d) P[d] = (ea * a.center[d] + eb * b.center[d]) / p;
      for (int ic = 0; ic < c.nprim; ++ic) {
        const double ec = c.exps[ic];
        const double alpha = p * ec / (p + ec);
        const double* Fi = Fc + sz(ic) * 3 * esc;
        for (int d = 0; d < 3; ++d)
          overlap3_1d(la, lb, lc, Eab + sz(d) * esab, Fi + sz(d) * esc, alpha, P[d] - c.center[d], f, G,
                      S + sz(d) * ssz);
        const double* Sx = S;
        const double* Sy = S + ssz;
        const double* Sz = S + 2 * ssz;
        double* pr = prim;
        for (int ca = 0; ca < nca; ++ca)
          for (int cb = 0; cb < ncb; ++cb) {
            const double* sx = Sx + (pa.i[ca] * (lb + 1) + pb.i[cb]) * (lc + 1);
            const double* sy = Sy + (pa.j[ca] * (lb + 1) + pb.j[cb]) * (lc + 1);
            const double* sz_ = Sz + (pa.k[ca] * (lb + 1) + pb.k[cb]) * (lc + 1);
            for (int cc = 0; cc < ncc; ++cc, ++pr) *pr = sx[pc.i[cc]] * sy[pc.j[cc]] * sz_[pc.k[cc]];
          }
        const double scale = std::pow(md::pi / (p + ec), 1.5);
        const ContractionIndex idx[3] = {contraction_index(a, ia), contraction_index(b, ib),
                                         contraction_index(c, ic)};
        accumulate_primitive(1, idx, scale, prim, contr);
      }
    }

  const ShellView* sh[3] = {&a, &b, &c};
  finish_block(1, sh, ang, contr, out, ws);
}

}  // namespace gtoint::oracle
