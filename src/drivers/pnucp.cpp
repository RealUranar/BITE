// pnucp: W = sum_x <d_x mu| V_nuc |d_x nu> (bite/relativistic.hpp).
//
// Every shell s (angular momentum l, internal coefficients c) contributes two raw cartesian auxiliary
// shells to one auxiliary basis: P_s (l+1, coefficients 2a c) and M_s (l-1, coefficients c; none for l = 0).
// For the cartesian component (i,j,k) of s: d/dx = i M(i-1,j,k) - P(i+1,j,k), and likewise for y, z.
// N = nuclear(aux) gives all needed attraction integrals; W is the sum over x,y,z of the products.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/engine.hpp"
#include "bite/relativistic.hpp"
#include "drivers/parallel.hpp"
#include "math/cart2sph.hpp"

namespace bite {

namespace {
// derivative terms of cartesian component (i,j,k) along direction d: up to two (aux shell kind, comp, weight)
struct Term {
  bool up;  // true: P shell (l+1), false: M shell (l-1)
  int comp;
  double w;
};
struct TT {
  int n = 0;
  Term t[2];
};
int terms(int l, int ci, int d, Term* t) {
  int p[3];
  cart_powers(l, ci, p[0], p[1], p[2]);
  int n = 0;
  int q[3] = {p[0], p[1], p[2]};
  q[d] += 1;
  t[n++] = {true, cart_index(q[0], q[1], q[2]), -1.0};
  if (p[d] > 0) {
    q[d] -= 2;
    t[n++] = {false, cart_index(q[0], q[1], q[2]), static_cast<double>(p[d])};
  }
  return n;
}
// auxiliary raw cartesian basis; pidx[s] / midx[s] = its shell index (midx = npos for l = 0)
constexpr std::size_t npos = static_cast<std::size_t>(-1);
struct Aux {
  Basis ab;
  std::vector<std::size_t> pidx, midx;
};
Aux make_aux(const Basis& basis) {
  const std::size_t ns = basis.nshell();
  std::vector<Shell> aux;
  std::vector<std::size_t> pidx(ns), midx(ns, npos);
  for (std::size_t s = 0; s < ns; ++s) {
    const ShellView v = basis.shell(s);
    if (v.l > 9)
      throw std::invalid_argument("pnucp: shell " + std::to_string(s) + " has l = " + std::to_string(v.l) +
                                  " > 9 (needs l = 11 intermediates)");
    Shell sh;
    sh.center = {v.center[0], v.center[1], v.center[2]};
    sh.exponents.assign(v.exps, v.exps + v.nprim);
    sh.ncontr = v.ncontr;
    sh.atom = v.atom;
    sh.l = v.l + 1;
    sh.coefficients.resize(static_cast<std::size_t>(v.ncontr) * static_cast<std::size_t>(v.nprim));
    for (int k = 0; k < v.ncontr; ++k)
      for (int p = 0; p < v.nprim; ++p) {
        const std::size_t i = static_cast<std::size_t>(k * v.nprim + p);
        sh.coefficients[i] = 2.0 * v.exps[p] * v.coefs[i];
      }
    pidx[s] = aux.size();
    aux.push_back(sh);
    if (v.l > 0) {
      sh.l = v.l - 1;
      sh.coefficients.assign(v.coefs, v.coefs + static_cast<std::size_t>(v.ncontr) * static_cast<std::size_t>(v.nprim));
      midx[s] = aux.size();
      aux.push_back(std::move(sh));
    }
  }
  return Aux{Basis(std::move(aux), Angular::Cartesian, Normalization::Raw), std::move(pidx), std::move(midx)};
}
}  // namespace

namespace drv {
// shortcut: old path kept for the same-binary A/B in bite_bench; remove after the quiet timing run
void pnucp_v0(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt);
void pnucp_v0(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const std::size_t nbf = basis.nbf();
  if (nbf == 0) return;
  if (out == nullptr) throw std::invalid_argument("pnucp: null output pointer");
  const std::size_t ns = basis.nshell();

  const Aux A = make_aux(basis);
  const Basis& ab = A.ab;
  const std::vector<std::size_t>& pidx = A.pidx;
  const std::vector<std::size_t>& midx = A.midx;
  const std::size_t na = ab.nbf();
  // shortcut: one dense nuclear() matrix over all auxiliary shells (~ (3 nbf_cart)^2 doubles) instead of
  // shell-pair blocks; fine up to a few thousand functions, use per-pair blocks beyond that.
  const std::vector<double> N = nuclear(ab, charges, opt);

  std::vector<double> cart, sph, scratch;
  const Angular ang = basis.angular();
  for (std::size_t s = 0; s < ns; ++s) {
    const ShellView vs = basis.shell(s);
    const int la = vs.l, nca = ncart(la);
    for (std::size_t t = 0; t < ns; ++t) {
      const ShellView vt = basis.shell(t);
      const int lb = vt.l, ncb = ncart(lb);
      cart.assign(static_cast<std::size_t>(nca) * static_cast<std::size_t>(ncb), 0.0);
      sph.resize(static_cast<std::size_t>(math::nsph(la)) * static_cast<std::size_t>(math::nsph(lb)));
      scratch.resize(math::cart2sph_block_scratch_size(la, lb));
      for (int ka = 0; ka < vs.ncontr; ++ka)
        for (int kb = 0; kb < vt.ncontr; ++kb) {
          std::fill(cart.begin(), cart.end(), 0.0);
          for (int ca = 0; ca < nca; ++ca)
            for (int cb = 0; cb < ncb; ++cb) {
              double acc = 0.0;
              for (int d = 0; d < 3; ++d) {
                Term ta[2], tb[2];
                const int na_ = terms(la, ca, d, ta), nb_ = terms(lb, cb, d, tb);
                for (int x = 0; x < na_; ++x) {
                  const ShellView ax = ab.shell(ta[x].up ? pidx[s] : midx[s]);
                  const std::size_t row = ax.offset + static_cast<std::size_t>(ka * ax.nfunc_per_contr + ta[x].comp);
                  for (int y = 0; y < nb_; ++y) {
                    const ShellView by = ab.shell(tb[y].up ? pidx[t] : midx[t]);
                    const std::size_t col = by.offset + static_cast<std::size_t>(kb * by.nfunc_per_contr + tb[y].comp);
                    acc += ta[x].w * tb[y].w * N[row * na + col];
                  }
                }
              }
              cart[static_cast<std::size_t>(ca * ncb + cb)] = acc;
            }
          const std::size_t r0 = vs.offset + static_cast<std::size_t>(ka * vs.nfunc_per_contr);
          const std::size_t c0 = vt.offset + static_cast<std::size_t>(kb * vt.nfunc_per_contr);
          if (ang == Angular::Cartesian) {
            for (int ca = 0; ca < nca; ++ca)
              for (int cb = 0; cb < ncb; ++cb)
                out[(r0 + static_cast<std::size_t>(ca)) * nbf + c0 + static_cast<std::size_t>(cb)] =
                    cart[static_cast<std::size_t>(ca * ncb + cb)];
          } else {
            math::cart2sph_block(la, lb, cart.data(), sph.data(), scratch.data());
            const int ma = math::nsph(la), mb = math::nsph(lb);
            for (int a = 0; a < ma; ++a)
              for (int b = 0; b < mb; ++b)
                out[(r0 + static_cast<std::size_t>(a)) * nbf + c0 + static_cast<std::size_t>(b)] =
                    sph[static_cast<std::size_t>(a * mb + b)];
          }
        }
    }
  }
  // exact symmetry: the two orders of summation differ in the last bit; keep the lower triangle
  for (std::size_t i = 0; i < nbf; ++i)
    for (std::size_t j = i + 1; j < nbf; ++j) out[i * nbf + j] = out[j * nbf + i];
}

}  // namespace drv

// Shell-pair blocks: for the pair (s, t), t <= s, the attraction blocks (P_s|M_s) x (P_t|M_t) come from the
// per-thread Engine and are combined in place; the upper triangle is mirrored at the end (exact symmetry).
void pnucp(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const std::size_t nbf = basis.nbf();
  if (nbf == 0) return;
  if (out == nullptr) throw std::invalid_argument("pnucp: null output pointer");
  const std::size_t ns = basis.nshell();
  const Aux A = make_aux(basis);
  std::vector<ShellView> bv, pv, mv;
  for (std::size_t s = 0; s < ns; ++s) {
    bv.push_back(basis.shell(s));
    pv.push_back(A.ab.shell(A.pidx[s]));
    mv.push_back(A.midx[s] != npos ? A.ab.shell(A.midx[s]) : pv.back());  // unused for l = 0
  }
  const Angular ang = basis.angular();
  const int nth = drv::resolve_threads(opt.nthreads);
  std::vector<Engine> eng;
  for (int i = 0; i < nth; ++i) eng.emplace_back(Angular::Cartesian);

  const std::vector<drv::Task> tasks = drv::plan_tasks(
      ns, opt.nthreads, [&](std::size_t s) { return std::pair<std::size_t, std::size_t>(0, s + 1); },
      [&](std::size_t s, std::size_t t) { return drv::shell_cost(pv[s]) * drv::shell_cost(pv[t]); });
  drv::parallel_tasks(tasks.size(), opt.nthreads, [&](std::size_t ti, drv::ThreadState& st) {
    const drv::Task tk = tasks[ti];
    Engine& e = eng[static_cast<std::size_t>(st.tid)];
    const std::size_t s = tk.row;
    const ShellView& vs = bv[s];
    const int la = vs.l, nca = ncart(la);
    std::vector<double> cart, sph, scratch;
    std::vector<TT> tabA, tabB;  // derivative terms per (cartesian component, direction)
    for (std::size_t t = tk.begin; t < tk.end; ++t) {
      const ShellView& vt = bv[t];
      const int lb = vt.l, ncb = ncart(lb);
      // N[x][y]: x, y = 0 (P, l+1) or 1 (M, l-1); copies of the Engine blocks, kept in the thread state
      std::vector<double>* store[2][2] = {{&st.blk, &st.tmp}, {&st.buf, &st.w}};
      const double* N[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
      const ShellView* sa[2] = {&pv[s], la > 0 ? &mv[s] : nullptr};
      const ShellView* sb[2] = {&pv[t], lb > 0 ? &mv[t] : nullptr};
      std::size_t ncol[2] = {0, 0};
      for (int y = 0; y < 2; ++y)
        if (sb[y]) ncol[y] = static_cast<std::size_t>(e.dim(*sb[y]));
      for (int x = 0; x < 2; ++x)
        for (int y = 0; y < 2; ++y)
          if (sa[x] && sb[y]) {
            const auto blk = e.nuclear(*sa[x], *sb[y], charges);
            store[x][y]->assign(blk.begin(), blk.end());
            N[x][y] = store[x][y]->data();
          }
      cart.resize(static_cast<std::size_t>(nca) * static_cast<std::size_t>(ncb));
      sph.resize(static_cast<std::size_t>(math::nsph(la)) * static_cast<std::size_t>(math::nsph(lb)));
      scratch.resize(math::cart2sph_block_scratch_size(la, lb));
      tabA.resize(3 * static_cast<std::size_t>(nca));
      tabB.resize(3 * static_cast<std::size_t>(ncb));
      for (int ca = 0; ca < nca; ++ca)
        for (int d = 0; d < 3; ++d) tabA[static_cast<std::size_t>(3 * ca + d)].n = terms(la, ca, d, tabA[static_cast<std::size_t>(3 * ca + d)].t);
      for (int cb = 0; cb < ncb; ++cb)
        for (int d = 0; d < 3; ++d) tabB[static_cast<std::size_t>(3 * cb + d)].n = terms(lb, cb, d, tabB[static_cast<std::size_t>(3 * cb + d)].t);
      for (int ka = 0; ka < vs.ncontr; ++ka)
        for (int kb = 0; kb < vt.ncontr; ++kb) {
          for (int ca = 0; ca < nca; ++ca)
            for (int cb = 0; cb < ncb; ++cb) {
              double acc = 0.0;
              for (int d = 0; d < 3; ++d) {
                const TT& A_ = tabA[static_cast<std::size_t>(3 * ca + d)];
                const TT& B_ = tabB[static_cast<std::size_t>(3 * cb + d)];
                const Term* ta = A_.t;
                const Term* tb = B_.t;
                const int na_ = A_.n, nb_ = B_.n;
                for (int x = 0; x < na_; ++x) {
                  const int xi = ta[x].up ? 0 : 1;
                  const std::size_t row = static_cast<std::size_t>(ka * sa[xi]->nfunc_per_contr + ta[x].comp);
                  for (int y = 0; y < nb_; ++y) {
                    const int yi = tb[y].up ? 0 : 1;
                    const std::size_t col = static_cast<std::size_t>(kb * sb[yi]->nfunc_per_contr + tb[y].comp);
                    acc += ta[x].w * tb[y].w * N[xi][yi][row * ncol[yi] + col];
                  }
                }
              }
              cart[static_cast<std::size_t>(ca * ncb + cb)] = acc;
            }
          const std::size_t r0 = vs.offset + static_cast<std::size_t>(ka * vs.nfunc_per_contr);
          const std::size_t c0 = vt.offset + static_cast<std::size_t>(kb * vt.nfunc_per_contr);
          const double* src = cart.data();
          int ma = nca, mb = ncb;
          if (ang != Angular::Cartesian) {
            math::cart2sph_block(la, lb, cart.data(), sph.data(), scratch.data());
            src = sph.data();
            ma = math::nsph(la);
            mb = math::nsph(lb);
          }
          for (int a = 0; a < ma; ++a)
            for (int b = 0; b < mb; ++b)
              out[(r0 + static_cast<std::size_t>(a)) * nbf + c0 + static_cast<std::size_t>(b)] =
                  src[static_cast<std::size_t>(a * mb + b)];
        }
    }
  });
  // exact symmetry: only t <= s was computed; the lower triangle is kept
  for (std::size_t i = 0; i < nbf; ++i)
    for (std::size_t j = i + 1; j < nbf; ++j) out[i * nbf + j] = out[j * nbf + i];
}

std::vector<double> pnucp(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt) {
  std::vector<double> w(basis.nbf() * basis.nbf());
  pnucp(basis, charges, w.data(), opt);
  return w;
}

}  // namespace bite
