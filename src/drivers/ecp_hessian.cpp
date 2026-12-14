// ecp_hessian and ecp_deriv_atoms (bite/ecp.hpp): second derivatives of sum_mn D_mn <m|U|n> and the per-atom first
// derivative matrices of U, both with respect to atom positions, every centre moving with its atom (function centres
// through Shell::atom, ECP centres through EcpCenter::atom; -1: fixed). Conventions of ecp_gradient.
//
// ecp_hessian. Per shell pair (i >= j) and ECP centre C one kernel call (ecpk::cart_block_hess) gives the blocks of
// the l+2, l+1, l, l-1, l-2 shells (coefficients 4 a^2 c, 2 a c, 2 a c, c, c) of a and b from which
//     d/dA_u G_i = 2 a G_{i+1} - i G_{i-1}   (per cartesian direction, G_i = x_A^i exp(-a x_A^2)),
//     d2/dA_u dA_u = 4 a^2 G_{i+2} - 2 a (2 i + 1) G_i + i (i - 1) G_{i-2},   u != v: products of the first derivatives
// assemble AA, AB and BB (6 + 9 + 6 cartesian component blocks, hess_combine); the weights, transformed back to the
// cartesian components once per pair, are contracted at once. The ECP centre follows from translational invariance
// (dC = -(dA + dB)):  AC = -(AA + AB),  BC = -(AB^T + BB),  CC = AA + AB + AB^T + BB. A function ON the ECP centre (same
// atom, same position: on_centre) moves with it, so the integral depends on the other centre only; with a on C only
// BB is needed: H[b b] += BB, H[c c] += BB, H[b c] = H[c b]^T -= BB (likewise AA for b on C). A pair on one atom T
// (A and B move together, d/dT = -d/dC): H[T T] += CC, H[c c] += CC, H[T c] -= CC; nothing at all (no kernel call)
// when C is on T as well, which includes both functions on C.
// Accumulation: scheme (1) of hessian_accum.hpp (fixed chunks of shell pairs, one upper-triangle buffer each):
// bit-identical for every thread count. No screening (Hessian convention); the kernel's a-priori skip of integrals
// below 1e-17 per element stays.
//
// ecp_deriv_atoms. Per shell pair (i >= j) and centre the derivative blocks of ecp_gradient (deriv_blocks_both when
// both functions are off the centre, else deriv_block per side; a function on the centre contributes nothing of its
// own, as in ecp_gradient): gA, gB, added to the listed atoms of a, b and subtracted, gA + gB, from the atom of C.
// Every output element belongs to exactly one shell pair (no reduction): bit-identical for every thread count; each
// matrix depends only on its own atom (which kernels run depends on the pair and centre only, not on the list).
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/ecp.hpp"
#include "core/result_buffer.hpp"
#include "drivers/ecp_detail.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/ecp_kernel.hpp"
#include "math/cart2sph.hpp"

namespace bite {
namespace {

using std::size_t;
using namespace drv::ecpd;

// Views of the shells l+2, l+1, l, l-1, l-2 of s (coefficients 4 a^2 c, 2 a c, 2 a c, c, c; l < 0: absent).
struct HessShells {
  std::vector<double> c2, c4;
  ShellView v[5];
  explicit HessShells(const ShellView& s) {
    const size_t np = static_cast<size_t>(s.nprim);
    c2.resize(static_cast<size_t>(s.ncontr) * np);
    c4.resize(c2.size());
    for (int k = 0; k < s.ncontr; ++k)
      for (int p = 0; p < s.nprim; ++p) {
        const size_t e = static_cast<size_t>(k) * np + static_cast<size_t>(p);
        c2[e] = 2.0 * s.exps[p] * s.coefs[e];
        c4[e] = 2.0 * s.exps[p] * c2[e];
      }
    for (int k = 0; k < 5; ++k) {
      v[k] = s;
      v[k].l = s.l + 2 - k;
    }
    v[0].coefs = c4.data();
    v[1].coefs = c2.data();
    v[2].coefs = c2.data();
  }
};

// The shells of output o of ecpk::cart_block_hess (A side, B side).
const ShellView& out_a(const ShellView& a, const HessShells& ha, int o) {
  static constexpr int g[10] = {0, 2, 4, 1, 1, 3, 3, -1, -1, -1};
  return g[o] < 0 ? a : ha.v[g[o]];
}
const ShellView& out_b(const ShellView& b, const HessShells& hb, int o) {
  static constexpr int g[10] = {-1, -1, -1, 1, 3, 1, 3, 0, 2, 4};
  return g[o] < 0 ? b : hb.v[g[o]];
}

int powers_shift(const int* p, int u, int du, int v, int dv) {
  int q[3] = {p[0], p[1], p[2]};
  q[u] += du;
  q[v] += dv;
  return cart_index(q[0], q[1], q[2]);
}

// comp[c][ka][ca][kb][cb] (cartesian components of a and b), c = 0..5 AA (xx, xy, xz, yy, yz, zz), 6..14 AB (3 u + v),
// 15..20 BB, from the blocks blk[o] of cart_block_hess (only the groups of mask).
void hess_combine(const ShellView& a, const ShellView& b, int mask, const double* const* blk, double* comp) {
  const int la = a.l, lb = b.l, na = ncart(la), nb = ncart(lb), Ka = a.ncontr, Kb = b.ncontr;
  const size_t B = static_cast<size_t>(Ka) * na * static_cast<size_t>(Kb) * nb;
  // element (ka, c1, kb, c2) of a block of the shells of degrees la + da, lb + db
  const auto at = [&](int da, int db, int ka, int c1, int kb, int c2) {
    return ((static_cast<size_t>(ka) * static_cast<size_t>(ncart(la + da)) + static_cast<size_t>(c1)) * Kb + kb) *
               static_cast<size_t>(ncart(lb + db)) +
           static_cast<size_t>(c2);
  };
  for (int ka = 0; ka < Ka; ++ka)
    for (int ca = 0; ca < na; ++ca) {
      int pa[3];
      cart_powers(la, ca, pa[0], pa[1], pa[2]);
      for (int kb = 0; kb < Kb; ++kb)
        for (int cb = 0; cb < nb; ++cb) {
          int pb[3];
          cart_powers(lb, cb, pb[0], pb[1], pb[2]);
          const size_t e = ((static_cast<size_t>(ka) * na + ca) * Kb + kb) * nb + cb;
          // d2/dX_u dX_v of one side (X = A: s = 0, X = B: s = 1) from the blocks p2 (l+2), p0 (l, coefficients 2 a c),
          // m2 (l-2)
          const auto second = [&](int s, const int* p, const double* p2, const double* p0, const double* m2, double* dst) {
            for (int c = 0; c < 6; ++c) {
              const int u = kernel::kHessComp[c][0], v = kernel::kHessComp[c][1];
              const auto idx = [&](int k, int d) { return s == 0 ? at(d, 0, ka, k, kb, cb) : at(0, d, ka, ca, kb, k); };
              double x;
              if (u == v) {
                x = p2[idx(powers_shift(p, u, 1, u, 1), 2)] - (2.0 * p[u] + 1.0) * p0[idx(s == 0 ? ca : cb, 0)];
                if (p[u] >= 2) x += p[u] * (p[u] - 1.0) * m2[idx(powers_shift(p, u, -1, u, -1), -2)];
              } else {
                x = p2[idx(powers_shift(p, u, 1, v, 1), 2)];
                if (p[v] > 0) x -= p[v] * p0[idx(powers_shift(p, u, 1, v, -1), 0)];
                if (p[u] > 0) x -= p[u] * p0[idx(powers_shift(p, u, -1, v, 1), 0)];
                if (p[u] > 0 && p[v] > 0) x += static_cast<double>(p[u] * p[v]) * m2[idx(powers_shift(p, u, -1, v, -1), -2)];
              }
              dst[static_cast<size_t>(c) * B + e] = x;
            }
          };
          if (mask & 1) second(0, pa, blk[0], blk[1], blk[2], comp);
          if (mask & 4) second(1, pb, blk[7], blk[8], blk[9], comp + 15 * B);
          if (mask & 2)
            for (int u = 0; u < 3; ++u)
              for (int v = 0; v < 3; ++v) {
                const int ap = powers_shift(pa, u, 1, u, 0), bp = powers_shift(pb, v, 1, v, 0);
                double x = blk[3][at(1, 1, ka, ap, kb, bp)];
                if (pb[v] > 0) x -= pb[v] * blk[4][at(1, -1, ka, ap, kb, powers_shift(pb, v, -1, v, 0))];
                if (pa[u] > 0) {
                  const int am = powers_shift(pa, u, -1, u, 0);
                  x -= pa[u] * blk[5][at(-1, 1, ka, am, kb, bp)];
                  if (pb[v] > 0)
                    x += static_cast<double>(pa[u] * pb[v]) * blk[6][at(-1, -1, ka, am, kb, powers_shift(pb, v, -1, v, 0))];
                }
                comp[static_cast<size_t>(6 + 3 * u + v) * B + e] = x;
              }
        }
    }
}

// wc[ka][ca][kb][cb] = sum_{sa sb} C_a[sa][ca] w[ka][sa][kb][sb] C_b[sb][cb] (spherical), = w (cartesian); tmp:
// Ka nsph(la) Kb ncart(lb) doubles.
void weights_cart(const ShellView& a, const ShellView& b, bool sph, const double* w, double* tmp, double* wc) {
  const int la = a.l, lb = b.l, Ka = a.ncontr, Kb = b.ncontr;
  const size_t na = static_cast<size_t>(ncart(la)), nb = static_cast<size_t>(ncart(lb));
  if (!sph) {
    std::copy(w, w + static_cast<size_t>(Ka) * na * static_cast<size_t>(Kb) * nb, wc);
    return;
  }
  const size_t sa = static_cast<size_t>(nsph(la)), sb = static_cast<size_t>(nsph(lb));
  const double *Ca = math::cart2sph_matrix(la), *Cb = math::cart2sph_matrix(lb);
  for (size_t r = 0; r < static_cast<size_t>(Ka) * sa * static_cast<size_t>(Kb); ++r)  // r = (ka, sa, kb)
    for (size_t cb = 0; cb < nb; ++cb) {
      double s = 0.0;
      for (size_t j = 0; j < sb; ++j) s += w[r * sb + j] * Cb[j * nb + cb];
      tmp[r * nb + cb] = s;
    }
  const size_t row = static_cast<size_t>(Kb) * nb;  // one (ka, sa) row of tmp, one (ka, ca) row of wc
  for (int ka = 0; ka < Ka; ++ka)
    for (size_t ca = 0; ca < na; ++ca) {
      double* o = wc + (static_cast<size_t>(ka) * na + ca) * row;
      std::fill(o, o + row, 0.0);
      for (size_t i = 0; i < sa; ++i) {
        const double c = Ca[i * na + ca];
        if (c == 0.0) continue;
        const double* t = tmp + (static_cast<size_t>(ka) * sa + i) * row;
        for (size_t e = 0; e < row; ++e) o[e] += c * t[e];
      }
    }
}

}  // namespace

void ecp_hessian(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                 const ExecOptions& opt) {
  const char* what = "ecp_hessian";
  validate(basis, centers);
  drv::check_hessian_shells(basis, natom, what);
  drv::require_hessian_ptr(D, basis.nbf(), what, "D");
  drv::require_hessian_ptr(out, static_cast<size_t>(natom), what, "out");
  for (size_t ic = 0; ic < centers.size(); ++ic)
    if (centers[ic].atom >= natom)
      drv::hessian_arg_error(what, "atom index of ECP centre " + std::to_string(ic) + " >= natom");
  const size_t n = basis.nbf(), ns = basis.nshell();
  const bool sph = basis.angular() == Angular::Spherical;
  // work items: shell pairs i >= j in basis order; estimated cost ~ primitive pairs x raised block sizes x centres
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  if (!centers.empty()) {
    items.reserve(ns * (ns + 1) / 2);
    cost.reserve(ns * (ns + 1) / 2);
    for (size_t i = 0; i < ns; ++i)
      for (size_t j = 0; j <= i; ++j) {
        const ShellView a = basis.shell(i), b = basis.shell(j);
        items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
        cost.push_back(static_cast<double>(a.nprim * b.nprim) * ncart(a.l + 2) * ncart(b.l + 2) *
                       static_cast<double>(centers.size()));
      }
  }
  drv::HessianAccumulator acc(natom, cost);
  drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ch, drv::ThreadState& st) {
    double* sl = acc.slot(ch);
    EcpWork& wk = ecp_work(st);
    for (size_t it = acc.begin(ch); it < acc.end(ch); ++it) {
      const size_t i = items[it].first, j = items[it].second;
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc);
      // weights: D_mn + D_nm off the diagonal, D_mn on diagonal shell pairs (as ecp_gradient)
      std::vector<double>& w = st.w;
      w.resize(di * dj);
      double wmax = 0.0;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = a.offset + x, nu = b.offset + y;
          const double v = i == j ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
          w[x * dj + y] = v;
          wmax = std::max(wmax, std::abs(v));
        }
      if (wmax == 0.0) continue;
      const size_t B = cdim(a) * cdim(b);
      std::vector<double>& wc = wk.h[10];
      std::vector<double>& tmp = wk.h[11];
      wc.resize(B);
      tmp.resize(static_cast<size_t>(a.ncontr) * nsph(a.l) * static_cast<size_t>(b.ncontr) * ncart(b.l));
      weights_cart(a, b, sph, w.data(), tmp.data(), wc.data());
      const HessShells ha(a), hb(b);
      const bool same = a.atom == b.atom;
      for (const EcpCenter& c : centers) {
        // everything on one atom moves rigidly: no contribution (also covers both functions on C)
        if (same && c.atom == a.atom) continue;
        const bool on0 = on_centre(a, c), on1 = on_centre(b, c);
        const int mask = on0 ? 4 : on1 ? 1 : 7;
        double* blk[10];
        for (int o = 0; o < 10; ++o) {
          const int grp = o < 3 ? 1 : o < 7 ? 2 : 4;
          const ShellView &sa = out_a(a, ha, o), &sb = out_b(b, hb, o);
          const bool need = (mask & grp) && sa.l >= 0 && sb.l >= 0;
          wk.h[o].assign(need ? cdim(sa) * cdim(sb) : 0, 0.0);
          blk[o] = wk.h[o].data();
        }
        ecpk::cart_block_hess(a, b, ha.v, hb.v, mask, c.potential, c.position.data(), blk, wk.s);
        std::vector<double>& comp = wk.h[12];
        comp.resize(21 * B);
        hess_combine(a, b, mask, blk, comp.data());
        double hv[21] = {};
        for (int k = 0; k < 21; ++k) {
          const int grp = k < 6 ? 1 : k < 15 ? 2 : 4;
          if (!(mask & grp)) continue;
          const double* g = comp.data() + static_cast<size_t>(k) * B;
          double s = 0.0;
          for (size_t e = 0; e < B; ++e) s += wc[e] * g[e];
          hv[k] = s;
        }
        double AA[9], BB[9], AB[9], neg[9];
        if (mask != 7) {  // one function on C: only the other one's own block X; f its atom, e = c.atom
          const double* X6 = mask == 1 ? hv : hv + 15;
          const int f = mask == 1 ? a.atom : b.atom;
          drv::sym9(X6, 1.0, AA);
          drv::sym9(X6, -1.0, neg);
          acc.add_self(sl, f, AA);
          acc.add_self(sl, c.atom, AA);
          acc.add_pair(sl, f, c.atom, neg);
          continue;
        }
        drv::sym9(hv, 1.0, AA);
        drv::sym9(hv + 15, 1.0, BB);
        for (int e = 0; e < 9; ++e) AB[e] = hv[6 + e];
        double AC[9], BC[9], CC[9];
        for (int u = 0; u < 3; ++u)
          for (int v = u; v < 3; ++v)
            CC[3 * u + v] = CC[3 * v + u] = AA[3 * u + v] + AB[3 * u + v] + AB[3 * v + u] + BB[3 * u + v];
        if (same) {  // A and B move together (atom T): d/dT = -d/dC, only CC enters
          acc.add_self(sl, a.atom, CC);
          if (c.atom < 0) continue;
          for (int e = 0; e < 9; ++e) neg[e] = -CC[e];
          acc.add_self(sl, c.atom, CC);
          acc.add_pair(sl, a.atom, c.atom, neg);
          continue;
        }
        acc.add_self(sl, a.atom, AA);
        acc.add_self(sl, b.atom, BB);
        acc.add_pair(sl, a.atom, b.atom, AB);
        if (c.atom < 0) continue;  // fixed centre: its rows and columns are dropped
        for (int u = 0; u < 3; ++u)
          for (int v = 0; v < 3; ++v) {
            AC[3 * u + v] = -(AA[3 * u + v] + AB[3 * u + v]);
            BC[3 * u + v] = -(AB[3 * v + u] + BB[3 * u + v]);
          }
        acc.add_pair(sl, a.atom, c.atom, AC);
        acc.add_pair(sl, b.atom, c.atom, BC);
        acc.add_self(sl, c.atom, CC);
      }
    }
  });
  acc.finish(out, opt.nthreads);
}

std::vector<double> ecp_hessian(const Basis& basis, std::span<const EcpCenter> centers, std::span<const double> D,
                                const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf()) drv::hessian_arg_error("ecp_hessian", "D must have nbf x nbf elements");
  int na = drv::hessian_natom({&basis}, "ecp_hessian");
  for (const EcpCenter& c : centers) na = std::max(na, c.atom + 1);
  auto r = detail::result_buffer({static_cast<size_t>(3 * na), static_cast<size_t>(3 * na)});
  ecp_hessian(basis, centers, D.data(), na, r.data(), opt);
  return r;
}

void ecp_deriv_atoms(const Basis& basis, std::span<const EcpCenter> centers, std::span<const int> atoms, double* out,
                     const ExecOptions& opt) {
  validate(basis, centers);
  const size_t n = basis.nbf(), ns = basis.nshell(), K = atoms.size(), nc = centers.size();
  for (size_t i = 0; i < ns; ++i)
    if (basis.shell(i).atom < 0)
      throw std::invalid_argument("bite::ecp_deriv_atoms: shell " + std::to_string(i) + " has no atom (Shell::atom < 0)");
  for (size_t k = 0; k < K; ++k)
    if (atoms[k] < 0) throw std::invalid_argument("bite::ecp_deriv_atoms: atoms[" + std::to_string(k) + "] is negative");
  if (K == 0 || n == 0) return;
  if (out == nullptr) throw std::invalid_argument("bite::ecp_deriv_atoms: out is null");

  // distinct listed atoms (slots); slot of each output index k and of each centre
  std::vector<int> uat(atoms.begin(), atoms.end());
  std::sort(uat.begin(), uat.end());
  uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
  const size_t U = uat.size();
  auto slot_of = [&](int atom) -> int {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return atom >= 0 && it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  };
  std::vector<int> kslot(K), cslot(nc);
  for (size_t k = 0; k < K; ++k) kslot[k] = slot_of(atoms[k]);
  for (size_t ic = 0; ic < nc; ++ic) cslot[ic] = slot_of(centers[ic].atom);

  // work items: shell pairs i >= j, largest estimated cost first (load balance only: no reduction)
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  cost.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const ShellView a = basis.shell(i), b = basis.shell(j);
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      cost.push_back(static_cast<double>(a.nprim * b.nprim) * ncart(a.l + 1) * ncart(b.l + 1) *
                     static_cast<double>(nc + 1));
    }
  std::vector<size_t> order(items.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return cost[x] > cost[y]; });

  const bool sph = basis.angular() == Angular::Spherical;
  const size_t nn = n * n;
  drv::parallel_tasks(order.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    EcpWork& wk = ecp_work(st);
    const size_t i = items[order[t]].first, j = items[order[t]].second;
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    const size_t blkc = cdim(a) * cdim(b);
    const int ua = slot_of(a.atom), ub = slot_of(b.atom);
    st.buf.assign(U * 3 * blk, 0.0);  // X[u][x][f][f']: block of listed atom u
    double* X = st.buf.data();
    for (size_t ic = 0; ic < nc; ++ic) {
      const EcpCenter& c = centers[ic];
      const bool on[2] = {on_centre(a, c), on_centre(b, c)};
      if (on[0] && on[1]) continue;
      const int uc = cslot[ic];
      if (ua < 0 && ub < 0 && uc < 0) continue;  // touches no listed atom
      // g[side][x][f][f'] (output basis), the derivative blocks of ecp_gradient
      std::vector<double>& g = wk.h[0];
      g.assign(6 * blk, 0.0);
      const bool both = !on[0] && !on[1];
      if (both) {
        wk.dc.assign(3 * blkc, 0.0);
        wk.dc1.assign(3 * blkc, 0.0);
        deriv_blocks_both(a, b, c, wk.dc.data(), wk.dc1.data(), wk.s, wk.blk4);
      }
      for (int side = 0; side < 2; ++side) {
        if (on[side]) continue;
        if (!both) {
          wk.dc.assign(3 * blkc, 0.0);
          deriv_block(a, b, side, c, wk.dc.data(), wk.s, wk.bp, wk.bm);
        }
        const double* dside = both && side == 1 ? wk.dc1.data() : wk.dc.data();
        for (size_t x = 0; x < 3; ++x) {
          const double* v = dside + x * blkc;
          double* dst = g.data() + (static_cast<size_t>(side) * 3 + x) * blk;
          if (sph) {
            wk.tmp.resize(blkc);
            to_sph(a, b, v, wk.tmp.data(), dst);
          } else {
            std::copy(v, v + blk, dst);
          }
        }
      }
      const double* g0 = g.data();
      const double* g1 = g.data() + 3 * blk;
      if (ua >= 0 && !on[0]) {
        double* x = X + static_cast<size_t>(ua) * 3 * blk;
        for (size_t e = 0; e < 3 * blk; ++e) x[e] += g0[e];
      }
      if (ub >= 0 && !on[1]) {
        double* x = X + static_cast<size_t>(ub) * 3 * blk;
        for (size_t e = 0; e < 3 * blk; ++e) x[e] += g1[e];
      }
      if (uc >= 0) {
        double* x = X + static_cast<size_t>(uc) * 3 * blk;
        for (size_t e = 0; e < 3 * blk; ++e) x[e] -= g0[e] + g1[e];
      }
    }
    const bool diag = i == j;
    for (size_t k = 0; k < K; ++k) {
      const double* xk = X + static_cast<size_t>(kslot[k]) * 3 * blk;
      for (size_t c = 0; c < 3; ++c) {
        double* o = out + (3 * k + c) * nn;
        const double* xb = xk + c * blk;
        for (size_t f = 0; f < di; ++f) {
          const size_t mu = a.offset + f;
          for (size_t h = 0; h < dj; ++h) {
            const size_t nu = b.offset + h;
            const double v = diag ? 0.5 * (xb[f * dj + h] + xb[h * dj + f]) : xb[f * dj + h];
            o[mu * n + nu] = v;
            o[nu * n + mu] = v;
          }
        }
      }
    }
  });
}

std::vector<double> ecp_deriv_atoms(const Basis& basis, std::span<const EcpCenter> centers, std::span<const int> atoms,
                                    const ExecOptions& opt) {
  auto r = detail::result_buffer({atoms.size(), 3, basis.nbf(), basis.nbf()});
  ecp_deriv_atoms(basis, centers, atoms, r.data(), opt);
  return r;
}

}  // namespace bite
