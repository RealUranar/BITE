// ORACLE (tests/stress only): verbatim copy of prototype-v0:src/integrals/coulomb_4c.cpp (git tag prototype-v0),
// namespace gtoint::kernel renamed to gtoint::oracle. Independent generic McMurchie-Davidson reference.
// Four-centre electron-repulsion integrals (ab|cd), McMurchie-Davidson (see md/hermite.hpp).
//
// For a bra primitive pair (p, P) and a ket primitive pair (q, Q), alpha = p q / (p + q):
//   (ab|cd) = 2 pi^(5/2) / (p q sqrt(p + q))
//             * sum_{tuv} Eab_{tuv} sum_{t'u'v'} (-1)^(t'+u'+v') Ecd_{t'u'v'} R_{t+t',u+u',v+v'}(alpha, P - Q)
// with the range-separated operators handled inside the R seeds (md::hermite_r).
//
// Structure (correctness-first prototype, no screening):
//   1. every ket primitive pair: dense Hermite expansion of all cartesian component pairs, with the
//      ket sign folded in (md::hermite_pair_expand(..., true, ...)), plus q and Q; stored once;
//   2. every bra primitive pair (outer loop): its dense expansion, built once;
//   3. every primitive quartet: R up to L = la+lb+lc+ld, contraction E_ab . R . E_cd into a
//      primitive cartesian block [a][b][c][d] (contract_quartet: md::hermite_contract_r restricted
//      to the non-zero Hermite boxes of each component pair), accumulated with the contraction weights
//      (general contractions on every index) into the contracted cartesian block;
//   4. finish_block: copy (cartesian) or transform every index to real spherical harmonics.
// All scratch comes from the Workspace (the (ii|ii) cartesian block alone is 28^4 doubles).
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "oracle/kernels.hpp"
#include "md/hermite.hpp"

namespace gtoint::oracle {

namespace {

constexpr int kMaxL = 10;       // per-shell limit (spherical transformation)
constexpr int kMaxLTotal = 40;  // Boys function limit for la+lb+lc+ld

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL)
    throw std::invalid_argument("gtoint::kernel::coulomb_4c: shell angular momentum outside [0, 10]");
}

// Product centre of two primitives.
inline void product_centre(double ea, const double* A, double eb, const double* B, double* P) noexcept {
  const double p = ea + eb;
  for (int d = 0; d < 3; ++d) P[d] = (ea * A[d] + eb * B[d]) / p;
}

// Powers of all cartesian components of shell l in lexicographic order.
struct CartPowers {
  int n = 0;
  int i[ncart(kMaxL)], j[ncart(kMaxL)], k[ncart(kMaxL)];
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

// Primitive-quartet contraction of the dense pair expansions with R (same result as
// md::hermite_contract_r, but the known zeros of the dense expansions are skipped): the expansion
// of component pair (ca, cb) is non-zero only for t <= ia+ib, u <= ja+jb, v <= ka+kb.
//   step 1: Wt[h][k] = sum_{h' in box(k)} Eket[k][h'] R[h + h']         (all bra Hermite h)
//   step 2: out[i][k] = sum_{h in box(i)} Ebra[i][h] Wt[h][k]            (contiguous in k)
// Ebra: nab x nherm(la+lb), Eket: ncd x nherm(lc+ld) (with the ket sign), R up to la+lb+lc+ld.
// w: scratch of nherm(la+lb) doubles; Wt: nherm(la+lb) * ncd doubles; out: nab * ncd (overwritten).
void contract_quartet(const CartPowers& pa, const CartPowers& pb, const double* Ebra, const CartPowers& pc,
                      const CartPowers& pd, const double* Eket, const double* R, double* w, double* Wt,
                      double* out) noexcept {
  const int Lab = pa.i[0] + pb.i[0];  // component 0 is x^l
  const int Lcd = pc.i[0] + pd.i[0];
  const int nhab = md::nherm(Lab), nhcd = md::nherm(Lcd);
  const int ncd = pc.n * pd.n;
  // step 1
  int k = 0;
  for (int cc = 0; cc < pc.n; ++cc)
    for (int cd = 0; cd < pd.n; ++cd, ++k) {
      const double* ek = Eket + sz(k) * sz(nhcd);
      std::memset(w, 0, sz(nhab) * sizeof(double));
      const int tx = pc.i[cc] + pd.i[cd], ty = pc.j[cc] + pd.j[cd], tz = pc.k[cc] + pd.k[cd];
      for (int t2 = 0; t2 <= tx; ++t2)
        for (int u2 = 0; u2 <= ty; ++u2)
          for (int v2 = 0; v2 <= tz; ++v2) {
            const double e = ek[md::herm_index(t2, u2, v2)];
            if (e == 0.0) continue;
            int h = 0;
            for (int N = 0; N <= Lab; ++N)
              for (int t = N; t >= 0; --t)
                for (int u = N - t; u >= 0; --u, ++h) w[h] += e * R[md::herm_index(t + t2, u + u2, N - t - u + v2)];
          }
      for (int h = 0; h < nhab; ++h) Wt[sz(h) * sz(ncd) + sz(k)] = w[h];
    }
  // step 2
  int i = 0;
  for (int ca = 0; ca < pa.n; ++ca)
    for (int cb = 0; cb < pb.n; ++cb, ++i) {
      const double* eb = Ebra + sz(i) * sz(nhab);
      double* o = out + sz(i) * sz(ncd);
      std::memset(o, 0, sz(ncd) * sizeof(double));
      const int tx = pa.i[ca] + pb.i[cb], ty = pa.j[ca] + pb.j[cb], tz = pa.k[ca] + pb.k[cb];
      for (int t = 0; t <= tx; ++t)
        for (int u = 0; u <= ty; ++u)
          for (int v = 0; v <= tz; ++v) {
            const int h = md::herm_index(t, u, v);
            const double e = eb[h];
            if (e == 0.0) continue;
            const double* wt = Wt + sz(h) * sz(ncd);
            for (int kk = 0; kk < ncd; ++kk) o[kk] += e * wt[kk];
          }
    }
}

}  // namespace

void coulomb_4c(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
                Angular ang, Workspace& ws, double* out) {
  check_l(a);
  check_l(b);
  check_l(c);
  check_l(d);
  const int la = a.l, lb = b.l, lc = c.l, ld = d.l;
  const int Lab = la + lb, Lcd = lc + ld, L = Lab + Lcd;
  if (L > kMaxLTotal)
    throw std::invalid_argument("gtoint::kernel::coulomb_4c: la+lb+lc+ld exceeds the Boys function limit (40)");

  Workspace::Scope scope(ws);
  const int nab = ncart(la) * ncart(lb), ncd = ncart(lc) * ncart(ld);
  const int nhab = md::nherm(Lab), nhcd = md::nherm(Lcd), nh = md::nherm(L);
  const std::size_t contr_size =
      sz(cart_block_dim(a)) * sz(cart_block_dim(b)) * sz(cart_block_dim(c)) * sz(cart_block_dim(d));

  double* contr = (ang == Angular::Cartesian) ? out : ws.alloc(contr_size);
  std::memset(contr, 0, contr_size * sizeof(double));

  const std::size_t esz_ab = md::e_size(la, lb), esz_cd = md::e_size(lc, ld);
  double* E1 = ws.alloc(3 * (esz_ab > esz_cd ? esz_ab : esz_cd));

  // ---- 1. ket primitive pairs (expansion with the ket sign, q, Q) -----------------------------
  const int nkp_max = c.nprim * d.nprim;
  const std::size_t ket_stride = sz(ncd) * sz(nhcd);
  double* Eket = ws.alloc(sz(nkp_max) * ket_stride);
  double* ket_q = ws.alloc(sz(nkp_max) * 4);  // q, Qx, Qy, Qz
  double* ket_id = ws.alloc(sz(nkp_max));     // ic * d.nprim + id (exact small integers)
  int nkp = 0;
  for (int ic = 0; ic < c.nprim; ++ic)
    for (int id = 0; id < d.nprim; ++id) {
      const double ec = c.exps[ic], ed = d.exps[id];
      md::hermite_e_3d(lc, ld, ec, ed, c.center, d.center, E1);
      if (E1[0] * E1[esz_cd] * E1[2 * esz_cd] == 0.0) continue;  // Gaussian product underflows
      md::hermite_pair_expand(lc, ld, E1, true, Eket + sz(nkp) * ket_stride);
      double* kq = ket_q + sz(nkp) * 4;
      kq[0] = ec + ed;
      product_centre(ec, c.center, ed, d.center, kq + 1);
      ket_id[nkp] = static_cast<double>(ic * d.nprim + id);
      ++nkp;
    }

  if (nkp > 0) {
    double* Ebra = ws.alloc(sz(nab) * sz(nhab));
    double* R = ws.alloc(sz(nh));
    double* Rscratch = ws.alloc(sz(nh));
    double* w = ws.alloc(sz(nhab));
    double* Wt = ws.alloc(sz(ncd) * sz(nhab));
    double* prim = ws.alloc(sz(nab) * sz(ncd));
    const double pref0 = 2.0 * md::pi * md::pi * std::sqrt(md::pi);  // 2 pi^(5/2)
    const CartPowers pa(la), pb(lb), pc(lc), pd(ld);

    // ---- 2. bra primitive pairs ----------------------------------------------------------------
    for (int ia = 0; ia < a.nprim; ++ia)
      for (int ib = 0; ib < b.nprim; ++ib) {
        const double ea = a.exps[ia], eb = b.exps[ib];
        md::hermite_e_3d(la, lb, ea, eb, a.center, b.center, E1);
        if (E1[0] * E1[esz_ab] * E1[2 * esz_ab] == 0.0) continue;
        md::hermite_pair_expand(la, lb, E1, false, Ebra);
        const double p = ea + eb;
        double P[3];
        product_centre(ea, a.center, eb, b.center, P);

        // ---- 3. primitive quartets -------------------------------------------------------------
        for (int k = 0; k < nkp; ++k) {
          const double* kq = ket_q + sz(k) * 4;
          const double q = kq[0];
          const double PQ[3] = {P[0] - kq[1], P[1] - kq[2], P[2] - kq[3]};
          const double alpha = p * q / (p + q);
          md::hermite_r(L, alpha, PQ, omega, R, Rscratch);
          contract_quartet(pa, pb, Ebra, pc, pd, Eket + sz(k) * ket_stride, R, w, Wt, prim);
          const int kid = static_cast<int>(ket_id[k]);
          const int ic = kid / d.nprim, id = kid % d.nprim;
          const ContractionIndex idx[4] = {contraction_index(a, ia), contraction_index(b, ib),
                                           contraction_index(c, ic), contraction_index(d, id)};
          accumulate_primitive(1, idx, pref0 / (p * q * std::sqrt(p + q)), prim, contr);
        }
      }
  }

  // ---- 4. spherical transformation ----------------------------------------------------------------
  const ShellView* sh[4] = {&a, &b, &c, &d};
  finish_block(1, sh, ang, contr, out, ws);
}

}  // namespace gtoint::oracle
