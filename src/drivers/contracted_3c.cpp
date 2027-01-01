// Density-contracted three-index drivers (bite/density_fitting.hpp):
//   gamma[d][P]   = sum_{mu nu} D[d][mu][nu] T[mu][nu][P]
//   J[d][mu][nu]  = sum_P c[d][P] T[mu][nu][P]
// T = (mu nu|P) or <mu nu P>. Unique orbital shell pairs (i >= j) are the work items.
//   Coulomb metric (J-engine, integrals/coulomb_3c_batch.cpp): no AO block is formed. gamma: the pair density
//     block is folded into Hermite densities once per pair (kernel::hermite_density); every surviving
//     auxiliary shell then costs its R tables and one Hermite contraction (kernel::coulomb_3c_jdens). J: the
//     coefficients are folded into the solid-harmonic auxiliary kets, the pair's Hermite potential is
//     accumulated over all surviving auxiliary shells (kernel::coulomb_3c_jpot) and mapped to the AO block
//     once (kernel::hermite_apply). The auxiliary list of a pair is passed sorted by l (xorder).
//   Overlap metric: the blocks <ij k> are computed by the production kernel from pair data built once per
//     pair, contracted immediately and discarded.
// Screening (both): a (pair, auxiliary shell) block is skipped iff its density- or coefficient-weighted
// bound is below the threshold (compute_block), exactly as for the AO-block route.
//
// Determinism: the significant pairs are sorted by cost and cut into fixed chunks (drivers/
// contracted_detail.hpp); one chunk = one task, processed sequentially in a fixed order. J: every pair
// writes only its own block (and the mirror), so the result never depends on scheduling. gamma: each chunk
// accumulates into its own buffer and the buffers are folded in chunk order (J-engine: kFoldChunks chunks,
// fewer than for J, since every chunk folds a whole gamma-sized buffer). Both are bit-identical for every
// thread count.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/far_field.hpp"
#include "drivers/jaux_screen.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/screening.hpp"
#include "bite/density_fitting.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using kernel::Workspace;
using std::size_t;

constexpr size_t kMaxChunks = 1024;
// J-engine gamma: every chunk adds a whole gamma-sized buffer in the ordered fold, so fewer, larger chunks
constexpr size_t kFoldChunks = 256;

/// dot product with four independent partial sums (vectorises without reassociation flags)
inline double dot4(const double* x, const double* y, size_t n) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  size_t k = 0;
  for (; k + 4 <= n; k += 4) {
    s0 += x[k] * y[k];
    s1 += x[k + 1] * y[k + 1];
    s2 += x[k + 2] * y[k + 2];
    s3 += x[k + 3] * y[k + 3];
  }
  for (; k < n; ++k) s0 += x[k] * y[k];
  return (s0 + s1) + (s2 + s3);
}

enum class Mode { Gamma, J };

struct Contract3 {
  const Shells& O;
  const Shells& X;
  FitMetric metric;
  Mode mode;
  const ExecOptions& opt;
  double tau;
  size_t nd;
  const double* in;  // D (Gamma) or c (J)

  std::unique_ptr<OneCentreTable> aux;  // Coulomb: one-centre data (+ Q_P when screening)
  std::vector<drv::Envelope> envO, envX;
  std::vector<double> wP;  // J: max |c| per auxiliary shell (over all vectors)
  std::vector<PairIJ> pairs;
  std::vector<double> wpair;  // Gamma: density weight of every kept pair
  std::vector<double> qab;    // Coulomb + screening: Schwarz factor of every kept pair
  std::vector<std::uint32_t> xorder;  // auxiliary shells sorted by l (stable): the J-engine groups by l
  kernel::JAuxSet jset;               // Coulomb: J-engine tables (build_jset)
  std::vector<double> qx, wx;         // Q_P and min(1, w_P) in jset order (screening)
  std::vector<size_t> lgrp;           // l groups of jset: [lgrp[g], lgrp[g + 1])
  std::unique_ptr<FarField> far;      // Coulomb with opt.far_field, else null
  std::vector<FarField::Place> place;  // with far: of every kept pair

  Contract3(const Shells& o, const Shells& x, FitMetric m, Mode md, const ExecOptions& op, size_t ndv, const double* inp)
      : O(o), X(x), metric(m), mode(md), opt(op), tau(screen_threshold_finite(op, inp, md == Mode::Gamma ? ndv * o.nbf * o.nbf : ndv * x.nbf)), nd(ndv), in(inp) {
    const bool scr = tau > 0.0;
    const int nt = opt.nthreads;
    const size_t n = O.nbf, naux = X.nbf;
    if (metric == FitMetric::Coulomb) aux = std::make_unique<OneCentreTable>(X, nt, scr, opt.omega);
    if (scr) {
      envO.resize(O.size());
      envX.resize(X.size());
      for (size_t i = 0; i < O.size(); ++i) envO[i] = drv::shell_envelope(O.v[i], O.ang);
      for (size_t k = 0; k < X.size(); ++k) envX[k] = drv::shell_envelope(X.v[k], X.ang);
    }
    xorder.resize(X.size());
    for (size_t k = 0; k < X.size(); ++k) xorder[k] = static_cast<std::uint32_t>(k);
    std::stable_sort(xorder.begin(), xorder.end(), [&](std::uint32_t a, std::uint32_t b) { return X.v[a].l < X.v[b].l; });
    if (mode == Mode::J) {
      wP.assign(X.size(), 0.0);
      for (size_t k = 0; k < X.size(); ++k) {
        double w = 0.0;
        for (size_t d = 0; d < nd; ++d)
          for (size_t p = 0; p < X.dim[k]; ++p) w = std::max(w, std::fabs(in[d * naux + X.v[k].offset + p]));
        wP[k] = w;
      }
    }
    // all pairs i >= j with their weights
    std::vector<PairIJ> all;
    all.reserve(O.size() * (O.size() + 1) / 2);
    for (std::uint32_t i = 0; i < O.size(); ++i)
      for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
    std::vector<double> wall(all.size(), 1.0);
    if (mode == Mode::Gamma)
      parallel_for(all.size(), nt, [&](size_t p, ThreadState&) {
        const ShellView& a = O.v[all[p].i];
        const ShellView& b = O.v[all[p].j];
        const bool diag = all[p].i == all[p].j;
        double w = 0.0;
        for (size_t d = 0; d < nd; ++d) {
          const double* Dd = in + d * n * n;
          for (size_t x = 0; x < O.dim[all[p].i]; ++x)
            for (size_t y = 0; y < O.dim[all[p].j]; ++y) {
              const size_t mu = a.offset + x, nu = b.offset + y;
              const double v = diag ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
              w = std::max(w, std::fabs(v));
            }
        }
        wall[p] = w;
      });
    // screening of whole pairs: keep[p] if some auxiliary shell survives
    std::vector<double> qall(all.size(), 0.0);
    std::vector<unsigned char> keep(all.size(), 1);
    const bool masked = mode == Mode::J && !opt.pair_mask.empty();
    if (masked && opt.pair_mask.size() != all.size())
      throw std::invalid_argument("bite::contract_3c_coefficients: pair_mask needs one entry per shell pair");
    if (scr) {
      // per auxiliary shell: largest bound factor (Coulomb: Q_P, times min(1, w_P) for J)
      double xmax = 0.0, xmin = X.size() ? 1e300 : 0.0;
      if (metric == FitMetric::Coulomb)
        for (size_t k = 0; k < X.size(); ++k) {
          const double x = aux->q[k] * (mode == Mode::J ? std::min(1.0, wP[k]) : 1.0);
          xmax = std::max(xmax, x);
          xmin = std::min(xmin, x);
        }
      parallel_for(all.size(), nt, [&](size_t p, ThreadState& st) {
        const double wp = mode == Mode::Gamma ? std::min(1.0, wall[p]) : 1.0;
        const drv::PairEnvelope pe = drv::pair_envelope(envO[all[p].i], envO[all[p].j]);
        if (metric == FitMetric::Coulomb) {
          const double qenv = drv::schwarz_envelope(pe);
          if (!(qenv * xmax * wp >= tau)) {
            keep[p] = 0;
            return;
          }
          if (qenv * xmin * wp >= tau) {  // every block survives even with the envelope bound: no exact Q needed
            qall[p] = qenv;
            return;
          }
          Workspace::Scope s(st.ws);
          const kernel::ShellPairData pd = kernel::make_shell_pair_data(O.v[all[p].i], O.v[all[p].j], O.ang, st.ws);
          qall[p] = std::min(qenv, drv::schwarz_pair(pd, opt.omega, st.ws));
          if (!(qall[p] * xmax * wp >= tau)) keep[p] = 0;
        } else {
          bool any = false;
          for (size_t k = 0; k < X.size() && !any; ++k) {
            const double wk = mode == Mode::J ? std::min(1.0, wP[k]) : 1.0;
            any = drv::overlap3_bound(pe, envX[k]) * wp * wk >= tau;
          }
          keep[p] = any ? 1 : 0;
        }
      });
    }
    // kept pairs, largest first (stable: deterministic)
    std::vector<size_t> idx;
    for (size_t p = 0; p < all.size(); ++p)
      if (keep[p] && !(masked && !opt.pair_mask[p])) idx.push_back(p);
    auto pcost = [&](size_t p) { return O.cost(all[p].i) * O.cost(all[p].j); };
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return pcost(a) > pcost(b); });
    pairs.reserve(idx.size());
    for (size_t p : idx) {
      pairs.push_back(all[p]);
      wpair.push_back(wall[p]);
      qab.push_back(qall[p]);
    }
    if (metric == FitMetric::Coulomb) build_jset(scr);
    if (metric == FitMetric::Coulomb && opt.omega == 0 && opt.far_field > 0) far = std::make_unique<FarField>(O, jset, opt.far_field, nt);
    if (far && !far->on()) far.reset();
    if (!far) return;
    place.resize(pairs.size());
    parallel_for(pairs.size(), nt, [&](size_t r, ThreadState&) { place[r] = far->place(pairs[r]); });
    // by centre and class (pairs without one last): a chunk holds the moments and the near shells of a few
    std::vector<size_t> by(pairs.size());
    std::iota(by.begin(), by.end(), size_t{0});
    const auto key = [&](size_t r) { return place[r].cls < 0 ? far->centres() * FarField::kClasses : place[r].at * size_t{FarField::kClasses} + place[r].cls; };
    std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    const auto sorted = [&](auto& v) {
      auto w = v;
      for (size_t r = 0; r < by.size(); ++r) w[r] = v[by[r]];
      v = std::move(w);
    };
    sorted(pairs), sorted(wpair), sorted(qab), sorted(place);
  }

  /// J-engine auxiliary tables, once per call: the shells in J-engine order (jorder) as a kernel::JAuxSet,
  /// their Schwarz factors (qx) and J weights (wx) in the same order, and the l groups (lgrp). Gamma with
  /// screening: within an l group by Q_P descending (stable; NaN Q_P last, see drivers/jaux_screen.hpp), so
  /// that the surviving shells of a pair are a prefix of every group (gamma elements do not depend on the list
  /// order); J: xorder (Vh accumulates in list order).
  void build_jset(bool scr) {
    std::vector<std::uint32_t> jorder = xorder;
    if (scr && mode == Mode::Gamma)
      std::stable_sort(jorder.begin(), jorder.end(), [&](std::uint32_t a, std::uint32_t b) {
        return gamma_aux_before(X.v[a].l, aux->q[a], X.v[b].l, aux->q[b]);
      });
    std::vector<const kernel::ShellPairData*> cl(jorder.size());
    std::vector<size_t> co(jorder.size());
    for (size_t t = 0; t < jorder.size(); ++t) {
      cl[t] = &aux->d[jorder[t]];
      co[t] = X.v[jorder[t]].offset;
    }
    jset = kernel::make_jaux_set(cl, co);
    if (scr) {
      qx.resize(jorder.size());
      for (size_t t = 0; t < jorder.size(); ++t) qx[t] = aux->q[jorder[t]];
      if (mode == Mode::J) {
        wx.resize(jorder.size());
        for (size_t t = 0; t < jorder.size(); ++t) wx[t] = std::min(1.0, wP[jorder[t]]);
      }
    }
    lgrp.assign(1, 0);
    for (size_t t = 1; t < jorder.size(); ++t)
      if (X.v[jorder[t]].l != X.v[jorder[t - 1]].l) lgrp.push_back(t);
    lgrp.push_back(jorder.size());
  }

  double pair_cost(size_t r) const {
    return O.cost(pairs[r].i) * O.cost(pairs[r].j);
  }

  /// Is block (pair r, auxiliary shell k) computed?
  bool compute_block(size_t r, size_t k, const drv::PairEnvelope& pe) const {
    if (tau <= 0.0) return true;
    const double w = mode == Mode::Gamma ? std::min(1.0, wpair[r]) : std::min(1.0, wP[k]);
    if (w == 0.0) return false;
    const double bound = metric == FitMetric::Coulomb ? qab[r] * aux->q[k] : drv::overlap3_bound(pe, envX[k]);
    return bound * w >= tau;
  }

  /// Overlap metric: f(kidx, coff, nl, blk, ld) for the computed blocks of pair r, one auxiliary shell per
  /// call: block (auxiliary shell kidx[0]) is blk[row * ld + p], row < drow, p < dim(kidx[0]).
  template <class F>
  void for_blocks(size_t r, ThreadState& st, F&& f) const {
    const PairIJ pr = pairs[r];
    const size_t drow = O.dim[pr.i] * O.dim[pr.j];
    drv::PairEnvelope pe{};
    if (tau > 0.0) pe = drv::pair_envelope(envO[pr.i], envO[pr.j]);
    Workspace::Scope scope(st.ws);
    kernel::OverlapPairData opd{};
    bool have = false;
    for (size_t k = 0; k < X.size(); ++k) {
      if (!compute_block(r, k, pe)) continue;
      if (!have) {
        opd = kernel::make_overlap_pair_data(O.v[pr.i], O.v[pr.j], O.ang, st.ws);
        have = true;
      }
      const size_t dk = X.dim[k];
      st.fit(st.blk, drow * dk);
      kernel::overlap_3c(opd, X.v[k], st.ws, st.blk.data());
      const size_t zero = 0;
      f(&k, &zero, size_t{1}, st.blk.data(), dk);
    }
  }

  std::vector<size_t> chunks(size_t maxc = kMaxChunks) const {
    std::vector<double> c(pairs.size());
    for (size_t r = 0; r < pairs.size(); ++r) c[r] = pair_cost(r);
    return fixed_chunks(c, std::min(maxc, pairs.size()));
  }

  /// Coulomb metric, J-engine: the auxiliary shells of pair r that compute_block keeps, as ascending indices
  /// into jset; returns their number. Array from st.ws (caller's scope). Gamma: the survivors of an l group
  /// are a prefix of it (Q_P descending; (qab Q_P) w is monotone in Q_P), so the scan stops at the first
  /// shell that fails.
  /// near: the shells that are not in the far field of the pair (null: all).
  size_t aux_sel(size_t r, ThreadState& st, std::uint32_t*& sel, const std::vector<std::uint32_t>* near) const {
    const size_t n = near ? near->size() : jset.size();
    sel = reinterpret_cast<std::uint32_t*>(st.ws.alloc(n / 2 + 1));
    size_t m = 0;
    if (near) {
      const double w = mode == Mode::Gamma ? std::min(1.0, wpair[r]) : 1.0;
      for (std::uint32_t t : *near)
        if (const double v = mode == Mode::J && tau > 0 ? wx[t] : w; tau <= 0 || (v != 0.0 && aux_block_kept(qab[r], qx[t], v, tau))) sel[m++] = t;
      return m;
    }
    if (tau <= 0.0) {
      for (size_t t = 0; t < n; ++t) sel[m++] = static_cast<std::uint32_t>(t);
      return m;
    }
    const double qa = qab[r];
    const double* __restrict q = qx.data();
    if (mode == Mode::Gamma) {
      const double w = std::min(1.0, wpair[r]);
      if (w == 0.0) return 0;
      for (size_t g = 0; g + 1 < lgrp.size(); ++g)
        for (size_t t = lgrp[g], e = lgrp[g + 1]; t < e && aux_block_kept(qa, q[t], w, tau); ++t)
          sel[m++] = static_cast<std::uint32_t>(t);
    } else {
      // shortcut: J weights differ per shell, so no prefix: every auxiliary shell is tested for every pair
      const double* __restrict w = wx.data();
      for (size_t t = 0; t < n; ++t)
        if (w[t] != 0.0 && aux_block_kept(qa, q[t], w[t], tau)) sel[m++] = static_cast<std::uint32_t>(t);
    }
    return m;
  }

  /// The near shells of consecutive pairs with the same place
  struct NearList {
    const Contract3& c3;
    FarField::Place at{};
    std::vector<std::uint32_t> list{};
    const std::vector<std::uint32_t>* operator()(size_t r) {
      if (!c3.far || c3.place[r].cls < 0) return nullptr;
      if (at != c3.place[r]) c3.far->near(at = c3.place[r], list);
      return &list;
    }
  };

  void run_gamma(double* gamma) const {
    const size_t n = O.nbf, naux = X.nbf;
    std::fill(gamma, gamma + nd * naux, 0.0);
    if (pairs.empty()) return;
    if (metric == FitMetric::Coulomb) {
      run_gamma_jengine(gamma);
      return;
    }
    const std::vector<size_t> cb = chunks();
    const size_t nchunk = cb.size() - 1;
    OrderedFold fold(nchunk, nd * naux, gamma);
    parallel_tasks(nchunk, opt.nthreads, [&](size_t c, ThreadState& st) {
      double* buf = fold.acquire();
      for (size_t r = cb[c]; r < cb[c + 1]; ++r) {
        const PairIJ pr = pairs[r];
        const ShellView& sa = O.v[pr.i];
        const ShellView& sb = O.v[pr.j];
        const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
        const bool diag = pr.i == pr.j;
        // pair density Dp[d][row]: D_ab + D_ba off the diagonal (both orders of the pair), D_ab on it
        st.fit(st.tmp, nd * drow);
        for (size_t d = 0; d < nd; ++d) {
          const double* Dd = in + d * n * n;
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) {
              const size_t mu = sa.offset + x, nu = sb.offset + y;
              st.tmp[d * drow + x * dj + y] = diag ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
            }
        }
        const double* Dp = st.tmp.data();
        for_blocks(r, st, [&](const size_t* kidx, const size_t* coff, size_t nl, const double* blk, size_t ld) {
          // gpart[col] = sum_row Dp[row] blk[row][col] over the whole list width, then scattered
          st.fit(st.buf, ld);
          double* gp = st.buf.data();
          for (size_t d = 0; d < nd; ++d) {
            std::fill(gp, gp + ld, 0.0);
            const double* dp = Dp + d * drow;
            for (size_t row = 0; row < drow; ++row) {
              const double w = dp[row];
              if (w == 0.0) continue;
              const double* b = blk + row * ld;
              for (size_t col = 0; col < ld; ++col) gp[col] += w * b[col];
            }
            double* g = buf + d * naux;
            for (size_t i = 0; i < nl; ++i) {
              const size_t k = kidx[i], off = X.v[k].offset, dk = X.dim[k];
              for (size_t p = 0; p < dk; ++p) g[off + p] += gp[coff[i] + p];
            }
          }
        });
      }
      fold.submit(c, buf);
    });
  }

  /// gamma through the J-engine: per pair the AO pair density is folded into a Hermite density once
  /// (kernel::hermite_density); every auxiliary shell then needs only R tables and one Hermite contraction.
  void run_gamma_jengine(double* gamma) const {
    const size_t n = O.nbf, naux = X.nbf;
    const std::vector<size_t> cb = chunks(kFoldChunks);
    const size_t nchunk = cb.size() - 1;
    OrderedFold fold(nchunk, nd * naux, gamma);
    // the moments of a chunk's pairs: [centre, from that of its first pair][d][class]
    constexpr size_t kMoments = FarField::kClasses * FarField::kLen;
    std::vector<std::vector<double>> moments(far ? nchunk : 0);
    parallel_tasks(nchunk, opt.nthreads, [&](size_t c, ThreadState& st) {
      double* buf = fold.acquire();
      NearList near{*this};
      for (size_t r = cb[c]; r < cb[c + 1]; ++r) {
        const PairIJ pr = pairs[r];
        const ShellView& sa = O.v[pr.i];
        const ShellView& sb = O.v[pr.j];
        const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
        const bool diag = pr.i == pr.j;
        Workspace::Scope scope(st.ws);
        std::uint32_t* sel = nullptr;
        const size_t nl = aux_sel(r, st, sel, near(r));
        const bool expand = far && place[r].cls >= 0;
        if (nl == 0 && !expand) continue;
        const kernel::ShellPairData cpd = kernel::make_shell_pair_data(sa, sb, O.ang, st.ws);
        if (cpd.nprim == 0) continue;
        // pair density Dp[d][row]: D_ab + D_ba off the diagonal (both orders of the pair), D_ab on it
        double* Dp = st.ws.alloc(nd * drow);
        for (size_t d = 0; d < nd; ++d) {
          const double* Dd = in + d * n * n;
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) {
              const size_t mu = sa.offset + x, nu = sb.offset + y;
              Dp[d * drow + x * dj + y] = diag ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
            }
        }
        const size_t ldh = static_cast<size_t>(cpd.nprim) * static_cast<size_t>(cpd.nherm);
        double* Dh = st.ws.alloc(nd * ldh);
        kernel::hermite_density(cpd, nd, Dp, ldh, Dh);
        if (nl > 0)
          kernel::coulomb_3c_jdens(cpd, nd, Dh, ldh, Dp, jset, std::span<const std::uint32_t>(sel, nl), naux, opt.omega,
                                   st.ws, buf);
        if (!expand) continue;
        const size_t at = (place[r].at - place[cb[c]].at) * nd * kMoments;
        if (moments[c].size() <= at) moments[c].resize(at + nd * kMoments);
        for (size_t d = 0; d < nd; ++d)
          far->add_moments(cpd, place[r], Dh + d * ldh, &moments[c][at + d * kMoments + place[r].cls * FarField::kLen]);
      }
      fold.submit(c, buf);
    });
    if (!far) return;
    std::vector<double> M(far->centres() * kMoments);
    for (size_t d = 0; d < nd; ++d) {
      std::fill(M.begin(), M.end(), 0.0);
      for (size_t c = 0; c < nchunk; ++c)
        for (size_t a = 0; a * nd * kMoments < moments[c].size(); ++a)
          for (size_t i = 0; i < kMoments; ++i) M[(place[cb[c]].at + a) * kMoments + i] += moments[c][(a * nd + d) * kMoments + i];
      far->density(M.data(), gamma + d * naux);
    }
  }

  /// J through the J-engine: the Hermite potential Vh of every pair is accumulated over all surviving
  /// auxiliary shells (coefficients folded into the solid-harmonic kets first), then mapped to the AO
  /// block once (kernel::hermite_apply).
  void run_j_jengine(double* J) const {
    const size_t naux = X.nbf;
    const std::vector<size_t> cb = chunks();
    // the coefficients folded into the auxiliary kets once per call, not per (pair, auxiliary shell)
    const kernel::JCoefFold fold = kernel::fold_jcoef(jset, nd, in, naux);
    std::vector<std::vector<double>> local;
    for (size_t d = 0; far && d < nd; ++d) local.push_back(far->potential(in + d * naux));
    parallel_tasks(cb.size() - 1, opt.nthreads, [&](size_t c, ThreadState& st) {
      NearList near{*this};
      for (size_t r = cb[c]; r < cb[c + 1]; ++r) {
        const PairIJ pr = pairs[r];
        const ShellView& sa = O.v[pr.i];
        const ShellView& sb = O.v[pr.j];
        const size_t drow = O.dim[pr.i] * O.dim[pr.j];
        Workspace::Scope scope(st.ws);
        double* acc = st.ws.alloc(nd * drow);
        std::fill(acc, acc + nd * drow, 0.0);
        std::uint32_t* sel = nullptr;
        const size_t nl = aux_sel(r, st, sel, near(r));
        const bool expand = far && place[r].cls >= 0;
        if (nl > 0 || expand) {
          const kernel::ShellPairData cpd = kernel::make_shell_pair_data(sa, sb, O.ang, st.ws);
          if (cpd.nprim > 0) {
            const size_t ldh = static_cast<size_t>(cpd.nprim) * static_cast<size_t>(cpd.nherm);
            double* Vh = st.ws.alloc(nd * ldh);
            std::fill(Vh, Vh + nd * ldh, 0.0);
            if (nl > 0)
              kernel::coulomb_3c_jpot(cpd, nd, in, naux, jset, fold, std::span<const std::uint32_t>(sel, nl), opt.omega,
                                      st.ws, Vh, ldh, acc);
            for (size_t d = 0; expand && d < nd; ++d)
              far->add_potential(cpd, place[r], &local[d][(place[r].at * FarField::kClasses + place[r].cls) * FarField::kLen], Vh + d * ldh);
            kernel::hermite_apply(cpd, nd, Vh, ldh, acc);
          }
        }
        store_j_block(pr, acc, J);
      }
    });
  }

  /// J[d] block of pair pr (and its mirror) from acc[d][row]; diagonal blocks symmetrised (lower = master)
  void store_j_block(PairIJ pr, double* acc, double* J) const {
    const size_t n = O.nbf;
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
    const bool diag = pr.i == pr.j;
    for (size_t d = 0; d < nd; ++d) {
      double* a = acc + d * drow;
      double* Jd = J + d * n * n;
      if (diag)
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y) a[x * dj + y] = a[y * dj + x];
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = sa.offset + x, nu = sb.offset + y;
          Jd[mu * n + nu] = a[x * dj + y];
          Jd[nu * n + mu] = a[x * dj + y];
        }
    }
  }

  void run_j(double* J) const {
    const size_t n = O.nbf, naux = X.nbf;
    std::fill(J, J + nd * n * n, 0.0);
    if (pairs.empty()) return;
    if (metric == FitMetric::Coulomb) {
      run_j_jengine(J);
      return;
    }
    const std::vector<size_t> cb = chunks();
    parallel_tasks(cb.size() - 1, opt.nthreads, [&](size_t c, ThreadState& st) {
      for (size_t r = cb[c]; r < cb[c + 1]; ++r) {
        const PairIJ pr = pairs[r];
        const size_t drow = O.dim[pr.i] * O.dim[pr.j];
        st.fit_zero(st.buf, nd * drow);
        double* acc = st.buf.data();
        for_blocks(r, st, [&](const size_t* kidx, const size_t* coff, size_t nl, const double* blk, size_t ld) {
          // coefficients of the listed shells gathered to the list's column order, then one dot per row
          st.fit(st.tmp, nd * ld);
          for (size_t d = 0; d < nd; ++d)
            for (size_t i = 0; i < nl; ++i) {
              const size_t k = kidx[i];
              std::copy(in + d * naux + X.v[k].offset, in + d * naux + X.v[k].offset + X.dim[k],
                        st.tmp.data() + d * ld + coff[i]);
            }
          for (size_t d = 0; d < nd; ++d) {
            const double* cv = st.tmp.data() + d * ld;
            double* a = acc + d * drow;
            for (size_t row = 0; row < drow; ++row) a[row] += dot4(blk + row * ld, cv, ld);
          }
        });
        store_j_block(pr, acc, J);
      }
    });
  }
};

drv::ThreadNeed contract_need(const Basis& orb, const Basis& aux, const ExecOptions& opt, size_t nd) {
  WorkspaceArgs a;
  a.aux = &aux;
  a.ndens = nd;
  return drv::thread_need(Workload::ContractThreeCenter, orb, opt, a);
}

}  // namespace

void contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t ndens, const double* D,
                         double* gamma, const ExecOptions& opt) {
  if (metric == FitMetric::Coulomb) drv::check_omega(opt.omega, "bite::contract_3c_density"), drv::check_far_field(opt.far_field, "bite::contract_3c_density");
  drv::check_screening(opt.screening, "bite::contract_3c_density");
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_ptr(D, ndens * n * n, "density");
  require_ptr(gamma, ndens * m, "gamma");
  if (ndens == 0 || m == 0) return;
  if (n == 0) {
    std::fill(gamma, gamma + ndens * m, 0.0);
    return;
  }
  // Coulomb metric only (the estimate's); the overlap metric ignores workspace_bytes_max
  const drv::WorkspaceBudget budget(metric == FitMetric::Coulomb ? opt : ExecOptions{}, "bite::contract_3c_density",
                                    [&] { return contract_need(orb, aux, opt, ndens); });
  const Contract3 c3(O, X, metric, Mode::Gamma, opt, ndens, D);
  c3.run_gamma(gamma);
}

std::vector<double> contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric, std::span<const double> D,
                                        const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("bite::contract_3c_density: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  auto g = detail::result_buffer({nd, aux.nbf()});
  contract_3c_density(orb, aux, metric, nd, D.data(), g.data(), opt);
  return g;
}

void contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t nvec, const double* c,
                              double* J, const ExecOptions& opt) {
  if (metric == FitMetric::Coulomb) drv::check_omega(opt.omega, "bite::contract_3c_coefficients"), drv::check_far_field(opt.far_field, "bite::contract_3c_coefficients");
  drv::check_screening(opt.screening, "bite::contract_3c_coefficients");
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_ptr(c, nvec * m, "coefficient");
  require_ptr(J, nvec * n * n, "J");
  if (nvec == 0 || n == 0) return;
  if (m == 0) {
    std::fill(J, J + nvec * n * n, 0.0);
    return;
  }
  const drv::WorkspaceBudget budget(metric == FitMetric::Coulomb ? opt : ExecOptions{},
                                    "bite::contract_3c_coefficients", [&] { return contract_need(orb, aux, opt, nvec); });
  const Contract3 c3(O, X, metric, Mode::J, opt, nvec, c);
  c3.run_j(J);
}

std::vector<double> contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric,
                                             std::span<const double> c, const ExecOptions& opt) {
  const size_t m = aux.nbf();
  if (m == 0 ? !c.empty() : c.size() % m != 0)
    throw std::invalid_argument("bite::contract_3c_coefficients: c.size() is not a multiple of nbf_aux");
  const size_t nv = m == 0 ? 0 : c.size() / m;
  auto J = detail::result_buffer({nv, orb.nbf(), orb.nbf()});
  contract_3c_coefficients(orb, aux, metric, nv, c.data(), J.data(), opt);
  return J;
}

}  // namespace bite
