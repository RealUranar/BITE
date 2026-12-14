// coulomb_4c_hessian (bite/hessians.hpp): second derivative of the J- and K-type four-centre energies of
// coulomb_4c_gradient at fixed densities.
//
// Conventions, densities and quartet weights are those of coulomb_4c_gradient (jk_gradient.cpp): symmetrised
// densities, unique shell quartets (P|Q), P = (I,J) >= Q = (K,L) over the kept shell pairs, orbit degeneracy
// f = (I!=J ? 2 : 1)(K!=L ? 2 : 1)(P!=Q ? 2 : 1) and the image-averaged weight
//     Wavg = sum_t cj/2 (A_ab B_cd + A_cd B_ab) + ck/4 (A_ac B_bd + A_bc B_ad + A_ad B_bc + A_bd B_ac),
// so a quartet contributes f * sum_{abcd} Wavg(abcd) d^2(ab|cd)/dX dY for every pair of centres X, Y.
// Kernel calls (integrals/hess_4c.hpp; one R evaluation per primitive quartet and call), chosen by atom coincidence
// (only atom sums enter the Hessian, and for every centre X the blocks XY summed over the four centres Y vanish):
//   bra and ket on two atoms each:  (d2 ab|cd) -> AA, AB, BB;  (d1 ab|dC cd) -> AC, BC;  (ab|dC dC cd) -> CC;
//                                   the D blocks by translational invariance (45 of 78 components computed);
//   ket on one atom (C, D on it):   (d2 ab|cd) only; the ket blocks of the atom by invariance (21 components);
//   bra on one atom:                (ab|d2 cd) only (CC, CD, DD); the bra blocks by invariance;
//   all four on one atom:           skipped (zero).
// Accumulation: drv::HessianAccumulator, items = rows p of the quartet triangle (bra pair with every ket r <= p),
// fixed chunks of the estimated cost, ket pairs in tiles of kTile within a chunk: bit-identical for every thread
// count, exactly symmetric.
// Memory (ExecOptions::buffer_bytes): if all views of the kept pairs (plain, d/dA, d2/dA2, d1, d2; E arrays) fit in
// buffer_bytes they are built once and held for the whole call (resident mode). Otherwise (streamed mode) the ket
// tiles are taken in phases: blocks of consecutive tiles whose ket views (plain, d/dA, d2/dA2, d2; on one atom plain,
// d2) take at most half of buffer_bytes (at least one tile) are built once and shared; in a phase, groups of
// consecutive chunks build the bra views (plain, d1, d2; on one atom plain) of their rows that meet the block and run
// its tiles, a group starting only while the bra views of the running groups fit next to the block; a chunk that
// does not fit alone runs alone and builds its bra views per tile in blocks of rows. The quartets, their order within
// each chunk (tiles ascending, then rows, then kets), the chunks and the views (each built independently from the
// plain pair data) are those of the resident mode, so the result is bit-identical for every buffer_bytes. Extra
// cost: the bra views are rebuilt once per phase, those of split chunks once per tile.
//
// Screening (opt.screening as coulomb_4c_gradient; Estimate is treated as Rigorous; docs/implementation.md part 2,
// section 5.6): pair factors Q (exact: sqrt of the largest (ab|ab)), Qd >= the Coulomb norm of every first
// derivative (A and B) and Qdd >= that of every second derivative (AA, AB, BB) of every function pair, from Gaussian
// envelopes of the derivative shells (drivers/hessian_bounds.hpp, as coulomb_3c_hessian). By Cauchy-Schwarz every
// element of every block of a quartet is bounded by M = max(Qdd_P Q_R, Qd_P Qd_R, Q_P Qdd_R) (also the D blocks: the
// bound is symmetric in the pairs). A quartet adds to one Hessian element a sum of blocks over the centres on two
// atoms; with sum_Y XY = 0 every such sum equals a sum of at most four blocks (2 x 2 centres), so the quartet changes
// each element by at most 4 f M sum_{abcd} |Wavg|, and sum |Wavg| is bounded by the shell-block sums of |A| and |B|
// (same form as Wavg). A quartet is skipped when this bound is below the threshold: each skipped quartet changes each
// element by less than the threshold. A pair is dropped (its views are never built) if its bound with the largest
// factors of any partner (f <= 8) is below the threshold.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/hessian_bounds.hpp"
#include "drivers/hessians_4c_detail.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/hess_4c.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite.hpp"

namespace bite {
namespace {

using drv::ctr::PairIJ;
using drv::ctr::Shells;
using kernel::Workspace;
using std::size_t;

constexpr size_t kTile = 32;  // ket pairs per cache tile inside a chunk

/// sqrt(max diagonal of (v|v)) of a pair-data view: exact Schwarz factor (also of a derivative view)
double view_schwarz(const kernel::ShellPairData& v, double omega, Workspace& ws) {
  if (v.nprim == 0 || v.E == nullptr) return 0.0;
  Workspace::Scope sc(ws);
  double* dg = ws.alloc(static_cast<size_t>(v.nrows));
  kernel::coulomb_4c_diag(v, omega, ws, dg);
  double m = 0.0;
  for (int r = 0; r < v.nrows; ++r) m = std::max(m, std::fabs(dg[r]));
  return std::sqrt(m);
}

size_t view_doubles(const kernel::ShellPairData& v) {
  return v.E ? static_cast<size_t>(v.nprim) * static_cast<size_t>(v.nherm) * static_cast<size_t>(v.nrows_pad) : 0;
}

// 3 x 3 block helpers (row-major)
inline void sym6(const double* c6, double f, double* b) {
  for (int u = 0; u < 3; ++u)
    for (int v = 0; v < 3; ++v) b[3 * u + v] = f * c6[kernel::kHessSym[u][v]];
}

void hessian_impl(const Basis& orb, size_t nterm, const double* Da, const double* Db, const double* cj,
                  const double* ck, int natom, double* out, const ExecOptions& opt, detail::Hess4cCount* count) {
  const char* what = "coulomb_4c_hessian";
  drv::check_exec(opt, "bite::coulomb_4c_hessian");
  drv::check_hessian_shells(orb, natom, what);
  const Shells O(orb);
  const size_t n = O.nbf, n2 = n * n, n3 = 3 * static_cast<size_t>(natom);
  drv::require_hessian_ptr(out, n3 * n3, what, "out");
  if (count) *count = {};
  std::fill(out, out + n3 * n3, 0.0);
  if (nterm == 0 || n == 0 || n3 == 0 || (cj == nullptr && ck == nullptr)) return;
  drv::require_hessian_ptr(Da, nterm * n2, what, "Da");
  drv::require_hessian_ptr(Db, nterm * n2, what, "Db");
  const int nt = opt.nthreads;
  const double tau = drv::ctr::screen_threshold(opt);
  const bool scr = tau > 0.0;
  const Angular ang = orb.angular();

  // symmetrised densities and the per-term weights cj/2, ck/4 of the image average (as coulomb_4c_gradient)
  std::vector<double> A(nterm * n2), B(nterm * n2), hj(nterm), hk(nterm);
  for (size_t t = 0; t < nterm; ++t) {
    hj[t] = cj ? 0.5 * cj[t] : 0.0;
    hk[t] = ck ? 0.25 * ck[t] : 0.0;
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        A[t * n2 + a * n + b] = 0.5 * (Da[t * n2 + a * n + b] + Da[t * n2 + b * n + a]);
        B[t * n2 + a * n + b] = 0.5 * (Db[t * n2 + a * n + b] + Db[t * n2 + b * n + a]);
      }
  }
  // screening: shell-block sums of |A|, |B| per term and a bound of sum |Wavg| over any quartet
  const size_t ns = O.size();
  std::vector<double> As, Bs;
  double wglob = 0.0;
  if (scr) {
    As.assign(nterm * ns * ns, 0.0);
    Bs.assign(nterm * ns * ns, 0.0);
    drv::parallel_for(ns, nt, [&](size_t I, drv::ThreadState&) {
      for (size_t t = 0; t < nterm; ++t)
        for (size_t J = 0; J < ns; ++J) {
          double sa = 0.0, sb = 0.0;
          for (size_t a = 0; a < O.dim[I]; ++a) {
            const size_t r = t * n2 + (O.v[I].offset + a) * n + O.v[J].offset;
            for (size_t b = 0; b < O.dim[J]; ++b) {
              sa += std::fabs(A[r + b]);
              sb += std::fabs(B[r + b]);
            }
          }
          As[(t * ns + I) * ns + J] = sa;
          Bs[(t * ns + I) * ns + J] = sb;
        }
    });
    for (size_t t = 0; t < nterm; ++t) {
      double ma = 0.0, mb = 0.0;
      for (size_t e = 0; e < ns * ns; ++e) {
        ma = std::max(ma, As[t * ns * ns + e]);
        mb = std::max(mb, Bs[t * ns * ns + e]);
      }
      wglob += (2.0 * std::fabs(hj[t]) + 4.0 * std::fabs(hk[t])) * ma * mb;
    }
  }

  // shell pairs (natural order); with screening their factors: Q exact (sqrt of the largest (ab|ab), as
  // coulomb_4c_gradient), Qd and Qdd from Gaussian envelopes of the derivative shells (drivers/hessian_bounds.hpp, as
  // coulomb_3c_hessian): an exact Schwarz factor of the 21-component second-derivative view costs a (d2 ab|d2 ab)
  // diagonal, more than the pair's share of the quartets for small or generally contracted high-l systems
  std::vector<PairIJ> all;
  all.reserve(ns * (ns + 1) / 2);
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const size_t np = all.size();
  std::vector<double> q(scr ? np : 0), qd(scr ? np : 0), qdd(scr ? np : 0);
  std::vector<int> npr(scr ? np : 0);  // primitive pairs of the plain pair data (for the view sizes)
  double qmax = 0.0, qdmax = 0.0, qddmax = 0.0;
  if (scr) {
    std::vector<drv::Envelope> env(ns);
    std::vector<drv::hbound::DerivEnv2> denv(ns);
    drv::parallel_for(ns, nt, [&](size_t i, drv::ThreadState& st) {
      env[i] = drv::shell_envelope(O.v[i], ang);
      denv[i] = drv::hbound::deriv_env2(O.v[i], ang, st.ws);
    });
    using drv::hbound::env_schwarz;
    drv::parallel_for(np, nt, [&](size_t p, drv::ThreadState& st) {
      const size_t i = all[p].i, j = all[p].j;
      {
        Workspace::Scope sc(st.ws);
        const kernel::ShellPairData base = kernel::make_shell_pair_data(O.v[i], O.v[j], ang, st.ws);
        npr[p] = base.nprim;
        q[p] = view_schwarz(base, opt.omega, st.ws);
      }
      const drv::hbound::DerivEnv2 &a = denv[i], &b = denv[j];
      // first derivatives: d/dA (shell i) and d/dB (shell j)
      const double dA = a.rs * (env_schwarz(a.p, env[j]) + (a.l1 > 0.0 ? a.l1 * env_schwarz(a.m, env[j]) : 0.0));
      const double dB = b.rs * (env_schwarz(env[i], b.p) + (b.l1 > 0.0 ? b.l1 * env_schwarz(env[i], b.m) : 0.0));
      // second derivatives AA, BB, and AB = (d a)(d b) <= rs_a rs_b (|p_a| + l_a |m_a|)(|p_b| + l_b |m_b|)
      auto dd = [&](const drv::hbound::DerivEnv2& e, const drv::Envelope& o) {
        const double mm = e.l2 > 0.0 ? e.l2 * env_schwarz(e.mm, o) : 0.0;
        return e.rs * (env_schwarz(e.pp, o) + e.w2 * env_schwarz(e.pm, o) + mm);
      };
      double ab = env_schwarz(a.p, b.p);
      if (b.l1 > 0.0) ab += b.l1 * env_schwarz(a.p, b.m);
      if (a.l1 > 0.0) ab += a.l1 * env_schwarz(a.m, b.p);
      if (a.l1 > 0.0 && b.l1 > 0.0) ab += a.l1 * b.l1 * env_schwarz(a.m, b.m);
      qd[p] = std::max(dA, dB);
      qdd[p] = std::max({dd(a, env[j]), dd(b, env[i]), a.rs * b.rs * ab});
    });
    for (size_t p = 0; p < np; ++p) {
      qmax = std::max(qmax, q[p]);
      qdmax = std::max(qdmax, qd[p]);
      qddmax = std::max(qddmax, qdd[p]);
    }
  }
  // pair kept unless its bound with the largest partner factors (f <= 8) is below tau (NaN keeps it)
  std::vector<std::uint32_t> kept;
  for (size_t p = 0; p < np; ++p)
    if (!scr || !(32.0 * std::max({qdd[p] * qmax, qd[p] * qdmax, q[p] * qddmax}) * wglob < tau))
      kept.push_back(static_cast<std::uint32_t>(p));
  const size_t K_ = kept.size();
  auto on_one_atom = [&](size_t k) { return O.v[all[kept[k]].i].atom == O.v[all[kept[k]].j].atom; };
  // view doubles (E arrays, as view_doubles) of kept pair k: every view (resident mode) and those of the bra and of
  // the ket role (streamed mode; see the header). Primitive pairs: exact with screening (from the Q pass), else
  // first the product bound and, if that exceeds the cap, exact from the plain pair data.
  struct VSize {
    size_t full = 0, bra = 0, ket = 0;
  };
  std::vector<VSize> vs(K_);
  auto vsize = [&](size_t k, size_t npp) {
    const size_t i = all[kept[k]].i, j = all[kept[k]].j;
    const int L = O.v[i].l + O.v[j].l;
    const size_t nr = O.dim[i] * O.dim[j];
    auto v = [&](int ncomp, int order) {
      return npp * static_cast<size_t>(md::nherm(L + order)) * ((static_cast<size_t>(ncomp) * nr + 3) & ~size_t{3});
    };
    const size_t b0 = v(1, 0), a1 = v(3, 1), a2 = v(6, 2), d1 = v(6, 1), d2 = v(21, 2);
    const bool one = on_one_atom(k);
    return VSize{b0 + a1 + a2 + d1 + d2, one ? b0 : b0 + d1 + d2, one ? b0 + d2 : b0 + a1 + a2 + d2};
  };
  auto plan_sizes = [&](const std::vector<int>& nk) {
    size_t s = 0;
    for (size_t k = 0; k < K_; ++k) {
      const size_t i = all[kept[k]].i, j = all[kept[k]].j;
      vs[k] = vsize(k, nk.empty() ? static_cast<size_t>(O.v[i].nprim) * static_cast<size_t>(O.v[j].nprim)
                                  : static_cast<size_t>(nk[k]));
      s += vs[k].full;
    }
    return s;
  };
  const size_t cap = opt.buffer_bytes / sizeof(double);
  std::vector<int> nk;
  if (scr) {
    nk.resize(K_);
    for (size_t k = 0; k < K_; ++k) nk[k] = npr[kept[k]];
  }
  size_t total = plan_sizes(nk);
  if (!scr && total > cap) {
    nk.resize(K_);
    drv::parallel_for(K_, nt, [&](size_t k, drv::ThreadState& st) {
      Workspace::Scope sc(st.ws);
      nk[k] = kernel::make_shell_pair_data(O.v[all[kept[k]].i], O.v[all[kept[k]].j], ang, st.ws).nprim;
    });
    total = plan_sizes(nk);
  }
  const bool resident = total <= cap;
  // resident mode: second-derivative views of all kept pairs (hp[k] for kept[k]) for the whole call
  std::vector<kernel::HessPair> hp(resident ? K_ : 0);
  std::vector<drv::PooledArena> arena(resident ? std::min<size_t>(K_, 64) : 0);
  if (resident) {
    constexpr unsigned kNeed = kernel::kHessNeedA | kernel::kHessNeedAA | kernel::kHessNeedD1 | kernel::kHessNeedD2;
    drv::parallel_tasks(arena.size(), nt, [&](size_t c, drv::ThreadState&) {
      for (size_t k = c; k < K_; k += arena.size())
        hp[k] = kernel::make_hess_pair(O.v[all[kept[k]].i], O.v[all[kept[k]].j], ang, kNeed, *arena[c]);
    });
  }
  if (count) {
    // unique quartets over all pairs minus those on one atom
    std::vector<size_t> on1(static_cast<size_t>(natom), 0);
    for (const PairIJ& pr : all)
      if (O.v[pr.i].atom == O.v[pr.j].atom) ++on1[static_cast<size_t>(O.v[pr.i].atom)];
    size_t v = np * (np + 1) / 2;
    for (size_t m : on1) v -= m * (m + 1) / 2;
    count->visited = v;
    for (size_t k = 0; k < K_; ++k) {
      if (!resident) {
        count->pair_doubles += vs[k].full;
        continue;
      }
      const kernel::HessPair& h = hp[k];
      count->pair_doubles += view_doubles(h.base) + view_doubles(h.da) + view_doubles(h.daa) +
                             view_doubles(h.d1) + view_doubles(h.d2);
    }
    if (resident) count->held_doubles = count->pair_doubles;
    count->streamed = !resident;
  }
  if (K_ == 0) return;
  // streamed mode: largest ket tile (tmax) and bra pair (bmax)
  size_t tmax = 0, bmax = 0;
  if (!resident) {
    std::vector<size_t> tile((K_ + kTile - 1) / kTile, 0);
    for (size_t k = 0; k < K_; ++k) {
      tile[k / kTile] += vs[k].ket;
      bmax = std::max(bmax, vs[k].bra);
    }
    tmax = *std::max_element(tile.begin(), tile.end());
    if (count) count->floor_doubles = tmax + bmax;
  }

  // per-quartet bound of the contribution to one element (see header)
  auto wsum = [&](const PairIJ& b, const PairIJ& k) {
    double w = 0.0;
    for (size_t t = 0; t < nterm; ++t) {
      const double* Mt = As.data() + t * ns * ns;
      const double* Nt = Bs.data() + t * ns * ns;
      auto a = [&](size_t i, size_t j) { return Mt[i * ns + j]; };
      auto c = [&](size_t i, size_t j) { return Nt[i * ns + j]; };
      w += std::fabs(hj[t]) * (a(b.i, b.j) * c(k.i, k.j) + a(k.i, k.j) * c(b.i, b.j)) +
           std::fabs(hk[t]) * (a(b.i, k.i) * c(b.j, k.j) + a(b.j, k.i) * c(b.i, k.j) + a(b.i, k.j) * c(b.j, k.i) +
                               a(b.j, k.j) * c(b.i, k.i));
    }
    return w;
  };
  auto degen = [&](size_t p, size_t r) {
    const PairIJ bra = all[kept[p]], ket = all[kept[r]];
    return (bra.i != bra.j ? 2.0 : 1.0) * (ket.i != ket.j ? 2.0 : 1.0) * (p != r ? 2.0 : 1.0);
  };
  auto skip = [&](size_t p, size_t r) {
    if (!scr) return false;
    const size_t P = kept[p], R = kept[r];
    const double M = std::max({qdd[P] * q[R], qd[P] * qd[R], q[P] * qdd[R]});
    return 4.0 * degen(p, r) * M * wsum(all[P], all[R]) < tau;
  };
  auto one_atom = [&](size_t p, size_t r) {
    const PairIJ bra = all[kept[p]], ket = all[kept[r]];
    const int a0 = O.v[bra.i].atom;
    return O.v[bra.j].atom == a0 && O.v[ket.i].atom == a0 && O.v[ket.j].atom == a0;
  };
  // items: rows p (bra pair p with every ket r <= p); cost as coulomb_4c_gradient (screened quartets 1 %)
  std::vector<double> pcost(K_);
  for (size_t p = 0; p < K_; ++p) pcost[p] = O.cost(all[kept[p]].i) * O.cost(all[kept[p]].j);
  std::vector<double> rowcost(K_, 0.0);
  drv::parallel_for(K_, nt, [&](size_t p, drv::ThreadState&) {
    double c = 0.0;
    for (size_t r = 0; r <= p; ++r) c += pcost[p] * pcost[r] * (skip(p, r) ? 0.01 : 1.0);
    rowcost[p] = c;
  });
  drv::HessianAccumulator acc(natom, rowcost);
  std::vector<size_t> ncomp_chunk(count ? acc.nchunk() : 0, 0);

  const size_t nch = acc.nchunk();
  // one unique quartet (p, r) of a chunk with views ab (bra p) and cd (ket r), added to the chunk's slot
  auto quartet = [&](drv::ThreadState& st, double* slot, size_t& computed, size_t p, size_t r,
                     const kernel::HessPair& ab, const kernel::HessPair& cd) {
    if (one_atom(p, r) || skip(p, r)) return;
    ++computed;
    const PairIJ bra = all[kept[p]], ket = all[kept[r]];
    const size_t I = bra.i, Jn = bra.j, Kn = ket.i, Ln = ket.j;
    const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
    const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
    const size_t skl = dk * dl, nel = di * dj * skl;
    const double deg = degen(p, r);
    const int at[4] = {O.v[I].atom, O.v[Jn].atom, O.v[Kn].atom, O.v[Ln].atom};
    // image-averaged weights W[ab][cd] (the loop of coulomb_4c_gradient)
    st.w.assign(nel, 0.0);
    double* W = st.w.data();
    for (size_t t = 0; t < nterm; ++t) {
      const double cJ = hj[t], cK = hk[t];
      if (cJ == 0.0 && cK == 0.0) continue;
      const double* At = A.data() + t * n2;
      const double* Bt = B.data() + t * n2;
      for (size_t a = 0; a < di; ++a) {
        const double* Aa = At + (oi + a) * n;
        const double* Ba = Bt + (oi + a) * n;
        for (size_t b = 0; b < dj; ++b) {
          const double* Ab = At + (oj + b) * n;
          const double* Bb = Bt + (oj + b) * n;
          const double aab = Aa[oj + b], bab = Ba[oj + b];
          double* Wr = W + (a * dj + b) * skl;
          for (size_t c = 0; c < dk; ++c) {
            const size_t kc = ok + c;
            const double* Acd = At + kc * n + ol;
            const double* Bcd = Bt + kc * n + ol;
            const double aac = Aa[kc], bac = Ba[kc], abc = Ab[kc], bbc = Bb[kc];
            double* Wc = Wr + c * dl;
            for (size_t d = 0; d < dl; ++d) {
              const size_t ld = ol + d;
              Wc[d] += cJ * (aab * Bcd[d] + Acd[d] * bab) +
                       cK * (aac * Bb[ld] + abc * Ba[ld] + Aa[ld] * bbc + Ab[ld] * bac);
            }
          }
        }
      }
    }
    // G[i][j]: deg-weighted 3 x 3 blocks d2/dX_i dX_j of the computed centres (i <= j); the derived group k
    // (the remaining centres, all on atom at_k) follows from invariance: G_ik = -sum_j G_ij, G_kk = -sum_i G_ik^T
    double G[4][4][9];
    int S[3], ns_ = 0, atk = 0;
    Workspace::Scope sc(st.ws);
    const bool bra1 = at[0] == at[1], ket1 = at[2] == at[3];
    auto put21 = [&](const double* v, int c0) {  // [AA | AB | BB] of centres c0, c0 + 1
      sym6(v, deg, G[c0][c0]);
      for (int e = 0; e < 9; ++e) G[c0][c0 + 1][e] = deg * v[6 + e];
      sym6(v + 15, deg, G[c0 + 1][c0 + 1]);
    };
    double v21[21];
    if (bra1) {  // ket second derivatives; the bra (one atom) by invariance
      kernel::contract_coulomb_4c_deriv(ab.base, cd.d2, opt.omega, st.ws, W, 21, false, v21);
      put21(v21, 2);
      S[0] = 2;
      S[1] = 3;
      ns_ = 2;
      atk = at[0];
    } else if (ket1) {  // bra second derivatives; the ket (one atom) by invariance
      kernel::contract_coulomb_4c_deriv(ab.d2, cd.base, opt.omega, st.ws, W, 21, true, v21);
      put21(v21, 0);
      S[0] = 0;
      S[1] = 1;
      ns_ = 2;
      atk = at[2];
    } else {  // A, B, C computed; D by invariance
      double v18[18], v6[6];
      kernel::contract_coulomb_4c_deriv(ab.d2, cd.base, opt.omega, st.ws, W, 21, true, v21);
      kernel::contract_coulomb_4c_deriv2(ab.d1, cd.da, opt.omega, st.ws, W, 6, 3, v18);
      kernel::contract_coulomb_4c_deriv(ab.base, cd.daa, opt.omega, st.ws, W, 6, false, v6);
      put21(v21, 0);
      for (int e = 0; e < 9; ++e) {
        G[0][2][e] = deg * v18[e];
        G[1][2][e] = deg * v18[9 + e];
      }
      sym6(v6, deg, G[2][2]);
      S[0] = 0;
      S[1] = 1;
      S[2] = 2;
      ns_ = 3;
      atk = at[3];
    }
    // G_ij for i > j in S
    auto blk = [&](int i, int j, int x, int y) { return i <= j ? G[i][j][3 * x + y] : G[j][i][3 * y + x]; };
    double Gk[3][9], Gkk[9];
    for (int a = 0; a < ns_; ++a)
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y) {
          double s = 0.0;
          for (int b = 0; b < ns_; ++b) s += blk(S[a], S[b], x, y);
          Gk[a][3 * x + y] = -s;
        }
    for (int x = 0; x < 3; ++x)
      for (int y = 0; y < 3; ++y) {
        double s = 0.0;
        for (int a = 0; a < ns_; ++a) s += Gk[a][3 * y + x];
        Gkk[3 * x + y] = -s;
      }
    for (int a = 0; a < ns_; ++a) {
      const int i = S[a];
      acc.add_self(slot, at[i], G[i][i]);
      for (int b = a + 1; b < ns_; ++b) acc.add_pair(slot, at[i], at[S[b]], G[i][S[b]]);
      acc.add_pair(slot, at[i], atk, Gk[a]);
    }
    acc.add_self(slot, atk, Gkk);
  };
  if (resident) {
    drv::parallel_tasks(nch, nt, [&](size_t ch, drv::ThreadState& st) {
      double* slot = acc.slot(ch);
      size_t computed = 0;
      const size_t p0 = acc.begin(ch), p1 = acc.end(ch);
      for (size_t qb = 0; qb < p1; qb += kTile)
        for (size_t p = std::max(p0, qb); p < p1; ++p) {
          const size_t hi = std::min(qb + kTile, p + 1);
          for (size_t r = qb; r < hi; ++r) quartet(st, slot, computed, p, r, hp[p], hp[r]);
        }
      if (count) ncomp_chunk[ch] = computed;
    });
  } else {
    // streamed mode: phases over blocks of consecutive ket tiles (ket views of the block shared, at most half the
    // cap or one tile); in a phase, groups of consecutive chunks hold the bra views of their rows that meet the block
    // (at most what one thread could if the whole team ran at once, and at most nchunk / (4 threads) chunks) and run
    // the block's tiles. A group starts only while the bra views of the running groups fit next to the ket block
    // (or none runs); a single chunk that does not fit runs alone and builds its bra views per tile in blocks of rows.
    // Every chunk still adds its quartets in its own order: tiles ascending (phases, then the tiles of a phase), rows
    // ascending, kets ascending.
    auto make = [&](size_t k, bool as_bra, Workspace& w) {
      const bool one = on_one_atom(k);
      const unsigned nd = as_bra ? (one ? 0u : kernel::kHessNeedD1 | kernel::kHessNeedD2)
                                 : (one ? kernel::kHessNeedD2
                                        : kernel::kHessNeedA | kernel::kHessNeedAA | kernel::kHessNeedD2);
      return kernel::make_hess_pair(O.v[all[kept[k]].i], O.v[all[kept[k]].j], ang, nd, w);
    };
    const size_t ntile = (K_ + kTile - 1) / kTile;
    std::vector<size_t> tk(ntile, 0);
    for (size_t k = 0; k < K_; ++k) tk[k / kTile] += vs[k].ket;
    const size_t team = static_cast<size_t>(drv::resolve_threads(nt));
    const size_t maxg = team == 1 ? nch : std::max<size_t>(1, nch / (4 * team));
    std::vector<double*> slots(nch);
    std::vector<size_t> ncomp(nch, 0);
    for (size_t c = 0; c < nch; ++c) slots[c] = acc.slot(c);
    // views live in workspaces of their own (not the arena pool), freed after their phase or group: memory
    // returned between groups and phases is not kept for the rest of the call
    const size_t nka = std::min<size_t>(K_, 64);
    std::vector<kernel::HessPair> kv;
    size_t held = 0, nsplit = 0;
    for (size_t t0 = 0; t0 < ntile;) {
      size_t t1 = t0 + 1, kd = tk[t0];
      while (t1 < ntile && kd + tk[t1] <= cap / 2) kd += tk[t1++];
      const size_t r0 = t0 * kTile, r1 = std::min(t1 * kTile, K_);
      std::vector<Workspace> kws(nka);
      kv.assign(r1 - r0, kernel::HessPair{});
      drv::parallel_tasks(nka, nt, [&](size_t a, drv::ThreadState&) {
        for (size_t r = r0 + a; r < r1; r += nka) kv[r - r0] = make(r, false, kws[a]);
      });
      // groups of the chunks with rows >= r0 (a suffix of the chunks)
      const size_t bcap = cap > kd ? cap - kd : 0, target = bcap / team;
      std::vector<size_t> gb, gneed;
      std::vector<char> gsplit;
      size_t gbra = 0;
      auto close = [&](size_t c) {
        gb.push_back(c);
        const bool split = gbra > bcap;
        gsplit.push_back(split ? 1 : 0);
        gneed.push_back(split ? std::max(bcap, bmax) : gbra);
        gbra = 0;
      };
      for (size_t c = 0; c < nch; ++c) {
        if (acc.end(c) <= r0) continue;
        size_t cb = 0;
        for (size_t p = std::max(acc.begin(c), r0); p < acc.end(c); ++p) cb += vs[p].bra;
        if (gb.empty())
          gb.push_back(c);
        else if (c > gb.back() && (gbra + cb > target || c - gb.back() == maxg))
          close(c);
        gbra += cb;
      }
      close(nch);
      const size_t ngroup = gb.size() - 1;
      std::mutex wm;
      std::condition_variable wcv;
      size_t wused = 0, wpeak = 0;
      bool aborted = false;
      drv::parallel_tasks(ngroup, nt, [&](size_t g, drv::ThreadState& st) {
        const size_t need = gneed[g];
        {
          std::unique_lock<std::mutex> lk(wm);
          wcv.wait(lk, [&] { return aborted || wused == 0 || wused + need <= bcap; });
          if (aborted) return;  // another group threw; parallel_tasks rethrows its exception
          wused += need;
          wpeak = std::max(wpeak, wused);
        }
        struct Release {
          std::mutex& m;
          std::condition_variable& cv;
          size_t& used;
          size_t n;
          ~Release() {
            {
              std::lock_guard<std::mutex> lk(m);
              used -= n;
            }
            cv.notify_all();
          }
        } release{wm, wcv, wused, need};
        try {
          const size_t c0 = gb[g], c1 = gb[g + 1];
          const size_t B0 = std::max(acc.begin(c0), r0), B1 = acc.end(c1 - 1);
          const bool hold = gsplit[g] == 0;
          Workspace bws;
          std::vector<kernel::HessPair> bv(B1 - B0);
          if (hold)
            for (size_t p = B0; p < B1; ++p) bv[p - B0] = make(p, true, bws);
          for (size_t qb = r0; qb < r1; qb += kTile)
            for (size_t c = c0; c < c1; ++c) {
              const size_t p0 = acc.begin(c), p1 = acc.end(c);
              if (qb >= p1) continue;
              auto rows = [&](size_t a, size_t b) {
                for (size_t p = a; p < b; ++p) {
                  const size_t hi = std::min(qb + kTile, p + 1);
                  for (size_t r = qb; r < hi; ++r) quartet(st, slots[c], ncomp[c], p, r, bv[p - B0], kv[r - r0]);
                }
              };
              if (hold) {
                rows(std::max(p0, qb), p1);
                continue;
              }
              for (size_t a = std::max(p0, qb); a < p1;) {
                Workspace::Scope bs(bws);
                size_t b = a, used = 0;
                for (; b < p1 && (b == a || used + vs[b].bra <= bcap); ++b) {
                  bv[b - B0] = make(b, true, bws);
                  used += vs[b].bra;
                }
                rows(a, b);
                a = b;
              }
            }
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(wm);
            aborted = true;
          }
          wcv.notify_all();
          throw;
        }
      });
      held = std::max(held, kd + wpeak);
      for (char x : gsplit) nsplit += static_cast<size_t>(x);
      t0 = t1;
    }
    if (count) {
      for (size_t c = 0; c < nch; ++c) ncomp_chunk[c] = ncomp[c];
      count->held_doubles = held;
      count->split_chunks = nsplit;
    }
  }
  acc.finish(out, nt);
  if (count) {
    for (size_t c : ncomp_chunk) count->computed += c;
  }
}

}  // namespace

void coulomb_4c_hessian(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                        const double* ck, int natom, double* out, const ExecOptions& opt) {
  hessian_impl(orb, nterm, Da, Db, cj, ck, natom, out, opt, nullptr);
}

std::vector<double> coulomb_4c_hessian(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                       std::span<const double> cj, std::span<const double> ck,
                                       const ExecOptions& opt) {
  const char* what = "coulomb_4c_hessian";
  drv::check_omega(opt.omega, "bite::coulomb_4c_hessian");
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !Da.empty() : Da.size() % n2 != 0) drv::hessian_arg_error(what, "Da.size() is not a multiple of nbf^2");
  const size_t nterm = n2 == 0 ? 0 : Da.size() / n2;
  if (Db.size() != Da.size()) drv::hessian_arg_error(what, "Db and Da differ in size");
  if ((!cj.empty() && cj.size() != nterm) || (!ck.empty() && ck.size() != nterm))
    drv::hessian_arg_error(what, "cj / ck must be empty or have one entry per term");
  const int na = drv::hessian_natom({&orb}, what);
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_4c_hessian(orb, nterm, Da.data(), Db.data(), cj.empty() ? nullptr : cj.data(),
                     ck.empty() ? nullptr : ck.data(), na, r.data(), opt);
  return r;
}

detail::Hess4cCount detail::coulomb_4c_hessian_counted(const Basis& orb, std::size_t nterm, const double* Da,
                                                       const double* Db, const double* cj, const double* ck,
                                                       int natom, double* out, const ExecOptions& opt) {
  Hess4cCount r;
  hessian_impl(orb, nterm, Da, Db, cj, ck, natom, out, opt, &r);
  return r;
}

}  // namespace bite
