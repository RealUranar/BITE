// Density-contracted three-index drivers (gtoint/density_fitting.hpp):
//   gamma[d][P]   = sum_{mu nu} D[d][mu][nu] T[mu][nu][P]
//   J[d][mu][nu]  = sum_P c[d][P] T[mu][nu][P]
// T = (mu nu|P) or <mu nu P>. Unique orbital shell pairs (i >= j) are the work items; a pair's shell
// blocks (ij|k) for all surviving auxiliary shells k are computed by the production kernels from pair data
// built once per pair, contracted immediately and discarded.
//
// Determinism: the significant pairs are sorted by cost and cut into fixed chunks (drivers/
// contracted_detail.hpp); one chunk = one task, processed sequentially in a fixed order. J: every pair
// writes only its own block (and the mirror), so the result never depends on scheduling. gamma: each chunk
// accumulates into its own buffer and the buffers are folded in chunk order. Both are bit-identical for
// every thread count.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "gtoint/density_fitting.hpp"
#include "integrals/kernels.hpp"

namespace gtoint {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using kernel::Workspace;
using std::size_t;

constexpr size_t kMaxChunks = 1024;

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

  Contract3(const Shells& o, const Shells& x, FitMetric m, Mode md, const ExecOptions& op, size_t ndv, const double* inp)
      : O(o), X(x), metric(m), mode(md), opt(op), tau(screen_threshold(op)), nd(ndv), in(inp) {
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
      if (keep[p]) idx.push_back(p);
    auto pcost = [&](size_t p) { return O.cost(all[p].i) * O.cost(all[p].j) * (O.v[all[p].i].l + O.v[all[p].j].l + 1); };
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return pcost(a) > pcost(b); });
    pairs.reserve(idx.size());
    for (size_t p : idx) {
      pairs.push_back(all[p]);
      wpair.push_back(wall[p]);
      qab.push_back(qall[p]);
    }
  }

  double pair_cost(size_t r) const {
    return O.cost(pairs[r].i) * O.cost(pairs[r].j) * (O.v[pairs[r].i].l + O.v[pairs[r].j].l + 1);
  }

  /// Is block (pair r, auxiliary shell k) computed?
  bool compute_block(size_t r, size_t k, const drv::PairEnvelope& pe) const {
    if (tau <= 0.0) return true;
    const double w = mode == Mode::Gamma ? std::min(1.0, wpair[r]) : std::min(1.0, wP[k]);
    if (w == 0.0) return false;
    const double bound = metric == FitMetric::Coulomb ? qab[r] * aux->q[k] : drv::overlap3_bound(pe, envX[k]);
    return bound * w >= tau;
  }

  /// f(kidx, coff, nl, blk, ld) for the computed blocks of pair r, a list at a time: block i (auxiliary
  /// shell kidx[i]) is blk[row * ld + coff[i] + p], row < drow, p < dim(kidx[i]). Coulomb: the surviving
  /// auxiliary shells go to the batched list kernel in groups of up to kList shells (each block is
  /// independent of the list composition, so the grouping does not affect results); overlap: one shell
  /// per call.
  template <class F>
  void for_blocks(size_t r, ThreadState& st, F&& f) const {
    constexpr size_t kList = 64;
    const PairIJ pr = pairs[r];
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t drow = O.dim[pr.i] * O.dim[pr.j];
    drv::PairEnvelope pe{};
    if (tau > 0.0) pe = drv::pair_envelope(envO[pr.i], envO[pr.j]);
    Workspace::Scope scope(st.ws);
    kernel::OverlapPairData opd{};
    kernel::ShellPairData cpd{};
    bool have = false;
    const kernel::ShellPairData** clist = reinterpret_cast<const kernel::ShellPairData**>(st.ws.alloc(kList));
    size_t* coff = reinterpret_cast<size_t*>(st.ws.alloc(kList));
    size_t* kidx = reinterpret_cast<size_t*>(st.ws.alloc(kList));
    size_t nl = 0, width = 0;
    auto flush = [&]() {
      if (nl == 0) return;
      st.blk.resize(drow * width);
      kernel::coulomb_3c(cpd, std::span<const kernel::ShellPairData* const>(clist, nl), coff, width, opt.omega, st.ws,
                         st.blk.data());
      f(kidx, coff, nl, st.blk.data(), width);
      nl = 0;
      width = 0;
    };
    for (size_t k = 0; k < X.size(); ++k) {
      if (!compute_block(r, k, pe)) continue;
      if (!have) {
        if (metric == FitMetric::Overlap)
          opd = kernel::make_overlap_pair_data(sa, sb, O.ang, st.ws);
        else
          cpd = kernel::make_shell_pair_data(sa, sb, O.ang, st.ws);
        have = true;
      }
      const size_t dk = X.dim[k];
      if (metric == FitMetric::Coulomb) {
        clist[nl] = &aux->d[k];
        coff[nl] = width;
        kidx[nl] = k;
        width += dk;
        if (++nl == kList) flush();
      } else {
        st.blk.resize(drow * dk);
        kernel::overlap_3c(opd, X.v[k], st.ws, st.blk.data());
        const size_t zero = 0;
        f(&k, &zero, size_t{1}, st.blk.data(), dk);
      }
    }
    flush();
  }

  std::vector<size_t> chunks() const {
    std::vector<double> c(pairs.size());
    for (size_t r = 0; r < pairs.size(); ++r) c[r] = pair_cost(r);
    return fixed_chunks(c, std::min(kMaxChunks, pairs.size()));
  }

  void run_gamma(double* gamma) const {
    const size_t n = O.nbf, naux = X.nbf;
    std::fill(gamma, gamma + nd * naux, 0.0);
    if (pairs.empty()) return;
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
        st.tmp.resize(nd * drow);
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
          st.buf.resize(ld);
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

  void run_j(double* J) const {
    const size_t n = O.nbf, naux = X.nbf;
    std::fill(J, J + nd * n * n, 0.0);
    if (pairs.empty()) return;
    const std::vector<size_t> cb = chunks();
    parallel_tasks(cb.size() - 1, opt.nthreads, [&](size_t c, ThreadState& st) {
      for (size_t r = cb[c]; r < cb[c + 1]; ++r) {
        const PairIJ pr = pairs[r];
        const ShellView& sa = O.v[pr.i];
        const ShellView& sb = O.v[pr.j];
        const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
        st.buf.assign(nd * drow, 0.0);
        double* acc = st.buf.data();
        for_blocks(r, st, [&](const size_t* kidx, const size_t* coff, size_t nl, const double* blk, size_t ld) {
          // coefficients of the listed shells gathered to the list's column order, then one dot per row
          st.tmp.resize(nd * ld);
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
        const bool diag = pr.i == pr.j;
        for (size_t d = 0; d < nd; ++d) {
          double* a = acc + d * drow;
          double* Jd = J + d * n * n;
          if (diag)  // exact symmetry inside the diagonal block: lower triangle is the master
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
    });
  }
};

}  // namespace

void contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t ndens, const double* D,
                         double* gamma, const ExecOptions& opt) {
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
  const Contract3 c3(O, X, metric, Mode::Gamma, opt, ndens, D);
  c3.run_gamma(gamma);
}

std::vector<double> contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric, std::span<const double> D,
                                        const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("gtoint::contract_3c_density: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  std::vector<double> g(nd * aux.nbf());
  contract_3c_density(orb, aux, metric, nd, D.data(), g.data(), opt);
  return g;
}

void contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t nvec, const double* c,
                              double* J, const ExecOptions& opt) {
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
  const Contract3 c3(O, X, metric, Mode::J, opt, nvec, c);
  c3.run_j(J);
}

std::vector<double> contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric,
                                             std::span<const double> c, const ExecOptions& opt) {
  const size_t m = aux.nbf();
  if (m == 0 ? !c.empty() : c.size() % m != 0)
    throw std::invalid_argument("gtoint::contract_3c_coefficients: c.size() is not a multiple of nbf_aux");
  const size_t nv = m == 0 ? 0 : c.size() / m;
  std::vector<double> J(nv * orb.nbf() * orb.nbf());
  contract_3c_coefficients(orb, aux, metric, nv, c.data(), J.data(), opt);
  return J;
}

}  // namespace gtoint
