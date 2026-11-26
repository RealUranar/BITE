// ORACLE (tests/stress only): verbatim copy of prototype-v0:src/integrals/coulomb_2c3c.cpp (git tag prototype-v0),
// namespace gtoint::kernel renamed to gtoint::oracle. Independent generic McMurchie-Davidson reference.
// Two-centre (a|b) and three-centre (ab|c) Coulomb kernels (McMurchie-Davidson, see md/hermite.hpp).
//
// Formulas (prefactors exact; Eab = 3-D Hermite expansion of the bra pair, Ec = one-centre
// expansion of a single shell, R = Hermite Coulomb integrals incl. range separation):
//
//   (ab|c) = 2 pi^(5/2) / (p q sqrt(p+q)) sum_{tuv} Eab_{tuv} sum_{t'u'v'} (-1)^(t'+u'+v') Ec_{t'u'v'}
//                                                       R_{t+t',u+u',v+v'}(alpha, P - C)
//            p = a + b, P = (aA + bB)/p, q = c, alpha = p q/(p + q).
//   (a|b)  = the same with the bra replaced by the one-centre expansion of a (p = a, P = A) and
//            the ket by that of b (q = b, Q = B).
//
// One-centre expansions are sparse: E_t^{i0} (b = 0) vanishes unless t <= i and t = i (mod 2), so
// for a ket component of angular momentum l every non-zero term has t'+u'+v' = l (mod 2) and the
// ket sign is the constant (-1)^l of the shell. It is folded into the class prefactor.
//
// Algorithm per bra primitive (pair):
//   1. Bra Hermite expansion (pair: hermite_e_3d(la, lb, ...); 2c: one-centre, lb = 0).
//   2. For every ket primitive: R(alpha, P - C) up to L = Lbra + lc, then the ket-contracted
//        W[cc][tuv] = sum_{t'u'v'} Ec[cc; t'u'v'] R[t+t', u+u', v+v']      (t+u+v <= Lbra)
//      (sparse in t'u'v'), and accumulate  Wsum[kc][cc][tuv] += pref * coef_c[kc][prim] * W.
//      Ket expansions are computed once per kernel call, not per bra primitive.
//   3. After the ket loop, ONE bra contraction per bra primitive pair:
//        prim[ca][cb][kc][cc] = sum_{tuv} Ex[ia,ib,t] Ey[ja,jb,u] Ez[ka,kb,v] Wsum[kc][cc][tuv]
//      followed by the bra general-contraction accumulation. The expensive Hermite -> cartesian
//      step therefore runs nprim_a*nprim_b*ncontr_c times instead of nprim_a*nprim_b*nprim_c.
//
// Hermite triples are stored here in a "box" layout (t outer, u, v inner and contiguous) rather
// than the tetrahedral herm_index order, so the innermost loops are unit-stride; R is permuted
// into that layout after hermite_r.
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "oracle/kernels.hpp"
#include "math/boys.hpp"
#include "md/hermite.hpp"

namespace gtoint::oracle {

namespace {

constexpr int kMaxL = 10;
constexpr int kMaxLtot = 3 * kMaxL;  // largest total L reachable by (ab|c) with l <= 10
static_assert(kMaxLtot <= math::boys_max_m);

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL)
    throw std::invalid_argument("gtoint::kernel: shell angular momentum outside [0, 10]");
}

// Box layout of Hermite triples t+u+v <= L: index = off[t][u] + v (v contiguous); nherm(L) entries.
struct BoxLayout {
  int L = 0;
  int off[kMaxLtot + 1][kMaxLtot + 1];
  explicit BoxLayout(int Lmax) noexcept : L(Lmax) {
    int n = 0;
    for (int t = 0; t <= L; ++t)
      for (int u = 0; u <= L - t; ++u) {
        off[t][u] = n;
        n += L - t - u + 1;
      }
  }
};

// Permutes R from the tetrahedral herm_index order to the box layout.
void herm_to_box(const BoxLayout& bl, const double* R, double* Rbox) noexcept {
  int h = 0;
  for (int N = 0; N <= bl.L; ++N)
    for (int t = N; t >= 0; --t)
      for (int u = N - t; u >= 0; --u, ++h) Rbox[bl.off[t][u] + (N - t - u)] = R[h];
}

// W[cc*nhb + box_b(t,u,v)] = sum_{t'u'v'} Ec[cc; t'u'v'] Rbox[box_r(t+t', u+u', v+v')], t+u+v <= Lb.
// Ec: three one-centre 1-D tables (hermite_e_3d(lc, 0, ...)), entry (i, t) at i*(lc+1) + t.
// Only the non-zero parity terms t' = i, i-2, ... are visited. No ket sign (see header).
void ket_w(int lc, const double* Ec, const BoxLayout& bb, const BoxLayout& br, const double* Rbox,
           double* W) noexcept {
  const int Lb = bb.L;
  const int nhb = md::nherm(Lb);
  const std::size_t n1 = sz((lc + 1) * (lc + 1));
  const double* Ex = Ec;
  const double* Ey = Ec + n1;
  const double* Ez = Ec + 2 * n1;
  double* w = W;
  for (int ic = lc; ic >= 0; --ic)
    for (int jc = lc - ic; jc >= 0; --jc, w += nhb) {
      const int kc = lc - ic - jc;
      std::memset(w, 0, sz(nhb) * sizeof(double));
      const double* ex = Ex + ic * (lc + 1);
      const double* ey = Ey + jc * (lc + 1);
      const double* ez = Ez + kc * (lc + 1);
      for (int t2 = ic & 1; t2 <= ic; t2 += 2)
        for (int u2 = jc & 1; u2 <= jc; u2 += 2) {
          const double exy = ex[t2] * ey[u2];
          for (int v2 = kc & 1; v2 <= kc; v2 += 2) {
            const double e = exy * ez[v2];
            for (int t = 0; t <= Lb; ++t)
              for (int u = 0; u <= Lb - t; ++u) {
                const double* r = Rbox + br.off[t + t2][u + u2] + v2;
                double* wr = w + bb.off[t][u];
                const int nv = Lb - t - u + 1;
                for (int v = 0; v < nv; ++v) wr[v] += e * r[v];
              }
          }
        }
    }
}

// prim[(ca*ncart(lb) + cb)*ncol + col] = sum_{tuv} Ex[ia,ib,t] Ey[ja,jb,u] Ez[ka,kb,v] Wsum[col*nhb + box(t,u,v)]
// E: three 1-D tables of hermite_e_3d(la, lb, ...); bb: box layout for L = la + lb (OVERWRITES prim).
void bra_contract(int la, int lb, const double* E, const BoxLayout& bb, int ncol, const double* Wsum,
                  double* prim) noexcept {
  const std::size_t n1 = md::e_size(la, lb);
  const int nhb = md::nherm(bb.L);
  double* o = prim;
  for (int ia = la; ia >= 0; --ia)
    for (int ja = la - ia; ja >= 0; --ja) {
      const int ka = la - ia - ja;
      for (int ib = lb; ib >= 0; --ib)
        for (int jb = lb - ib; jb >= 0; --jb) {
          const int kb = lb - ib - jb;
          const double* ex = E + md::e_index(la, lb, ia, ib, 0);
          const double* ey = E + n1 + md::e_index(la, lb, ja, jb, 0);
          const double* ez = E + 2 * n1 + md::e_index(la, lb, ka, kb, 0);
          const int tm = ia + ib, um = ja + jb, vm = ka + kb;
          for (int col = 0; col < ncol; ++col, ++o) {
            const double* wc = Wsum + sz(col) * sz(nhb);
            double acc = 0.0;
            for (int t = 0; t <= tm; ++t) {
              if (ex[t] == 0.0) continue;
              double acc_t = 0.0;
              for (int u = 0; u <= um; ++u) {
                if (ey[u] == 0.0) continue;
                const double* wr = wc + bb.off[t][u];
                double acc_u = 0.0;
                for (int v = 0; v <= vm; ++v) acc_u += ez[v] * wr[v];
                acc_t += ey[u] * acc_u;
              }
              acc += ex[t] * acc_t;
            }
            *o = acc;
          }
        }
    }
}

// Shared driver. Bra: shells (a, b) as a pair, or a alone (b == nullptr, two-centre case).
// Ket: shell k as a one-centre expansion.
void coulomb_md(const ShellView& a, const ShellView* b, const ShellView& k, double omega, Angular ang,
                Workspace& ws, double* out) {
  check_l(a);
  if (b) check_l(*b);
  check_l(k);
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b ? b->l : 0, lk = k.l;
  const int Lb = la + lb, L = Lb + lk;
  if (L > math::boys_max_m) throw std::invalid_argument("gtoint::kernel: total angular momentum exceeds Boys limit");
  const int nca = ncart(la), ncb = ncart(lb), nck = ncart(lk);
  const int ncol = k.ncontr * nck;
  const int nhb = md::nherm(Lb), nhr = md::nherm(L);
  const std::size_t contr_size =
      sz(cart_block_dim(a)) * (b ? sz(cart_block_dim(*b)) : std::size_t{1}) * sz(ncol);

  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));

  const std::size_t esb = md::e_size(la, lb);
  const std::size_t esk3 = 3 * md::e_size(lk, 0);
  double* Ebra = ws.alloc(3 * esb);
  double* Eket = ws.alloc(sz(k.nprim) * esk3);
  double* R = ws.alloc(sz(nhr));
  double* scratch = ws.alloc(sz(nhr));
  double* Rbox = ws.alloc(sz(nhr));
  double* W = ws.alloc(sz(nck) * sz(nhb));
  double* Wsum = ws.alloc(sz(ncol) * sz(nhb));
  double* prim = ws.alloc(sz(nca) * sz(ncb) * sz(ncol));

  // ket one-centre expansions, once per call
  for (int ik = 0; ik < k.nprim; ++ik)
    md::hermite_e_3d(lk, 0, k.exps[ik], 0.0, k.center, k.center, Eket + sz(ik) * esk3);

  const BoxLayout bb(Lb), br(L);
  const double sign = (lk & 1) ? -1.0 : 1.0;  // (-1)^(t'+u'+v') of the one-centre ket
  const double two_pi52 = 2.0 * std::pow(md::pi, 2.5);
  const double one = 1.0;

  const int nprim_b = b ? b->nprim : 1;
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < nprim_b; ++ib) {
      const double ea = a.exps[ia];
      const double eb = b ? b->exps[ib] : 0.0;
      const double p = ea + eb;
      const double* Bc = b ? b->center : a.center;
      md::hermite_e_3d(la, lb, ea, eb, a.center, Bc, Ebra);
      if (Ebra[0] * Ebra[esb] * Ebra[2 * esb] == 0.0) continue;  // Gaussian product underflows: exact 0
      double P[3];
      for (int d = 0; d < 3; ++d) P[d] = (ea * a.center[d] + eb * Bc[d]) / p;

      std::memset(Wsum, 0, sz(ncol) * sz(nhb) * sizeof(double));
      for (int ik = 0; ik < k.nprim; ++ik) {
        const double q = k.exps[ik];
        const double alpha = p * q / (p + q);
        const double PC[3] = {P[0] - k.center[0], P[1] - k.center[1], P[2] - k.center[2]};
        md::hermite_r(L, alpha, PC, omega, R, scratch);
        herm_to_box(br, R, Rbox);
        ket_w(lk, Eket + sz(ik) * esk3, bb, br, Rbox, W);
        const double pref = sign * two_pi52 / (p * q * std::sqrt(p + q));
        for (int kc = 0; kc < k.ncontr; ++kc) {
          const double w = pref * k.coefs[kc * k.nprim + ik];
          if (w == 0.0) continue;
          double* ws_k = Wsum + sz(kc) * sz(nck) * sz(nhb);
          const std::size_t n = sz(nck) * sz(nhb);
          for (std::size_t i = 0; i < n; ++i) ws_k[i] += w * W[i];
        }
      }
      bra_contract(la, lb, Ebra, bb, ncol, Wsum, prim);
      // the ket index is already contracted: treat it as one "cartesian" index of extent ncol
      const ContractionIndex ket_idx{ncol, 1, &one, 1};
      if (b) {
        const ContractionIndex idx[3] = {contraction_index(a, ia), contraction_index(*b, ib), ket_idx};
        accumulate_primitive(1, idx, 1.0, prim, contr);
      } else {
        const ContractionIndex idx[2] = {contraction_index(a, ia), ket_idx};
        accumulate_primitive(1, idx, 1.0, prim, contr);
      }
    }

  if (b) {
    const ShellView* sh[3] = {&a, b, &k};
    finish_block(1, sh, ang, contr, out, ws);
  } else {
    const ShellView* sh[2] = {&a, &k};
    finish_block(1, sh, ang, contr, out, ws);
  }
}

}  // namespace

void coulomb_2c(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws, double* out) {
  coulomb_md(a, nullptr, b, omega, ang, ws, out);
}

void coulomb_3c(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                Workspace& ws, double* out) {
  coulomb_md(a, &b, c, omega, ang, ws, out);
}

}  // namespace gtoint::oracle
