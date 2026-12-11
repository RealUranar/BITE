// Whole-tensor drivers: unique shell tuples are grouped into cost-balanced tasks (drivers/parallel.hpp)
// that an OpenMP team takes largest first; each thread owns a kernel Workspace and block buffers and
// writes its results (and all symmetric partners, and the exact zeros of screened blocks) straight into
// the caller's tensor, so every output element is written exactly once, by the thread that computed
// it. Screening (drivers/screening.hpp) only SKIPS blocks; every block that is computed comes from the
// same kernel call as without screening.
#include "bite/drivers.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/linalg.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/screening.hpp"
#include "bite/config.hpp"
#include "integrals/kernels.hpp"
#include "math/simd.hpp"

namespace bite {
namespace {

using drv::parallel_for;
using drv::parallel_tasks;
using drv::plan_tasks;
using drv::Task;
using drv::ThreadState;
using kernel::Workspace;
using std::size_t;

// ---- shell tables --------------------------------------------------------------------------------

struct Shells {
  std::vector<ShellView> v;
  std::vector<size_t> dim;
  size_t nbf = 0;
  size_t maxdim = 0;
  Angular ang;

  explicit Shells(const Basis& b) : ang(b.angular()) {
    v.reserve(b.nshell());
    dim.reserve(b.nshell());
    for (size_t i = 0; i < b.nshell(); ++i) {
      v.push_back(b.shell(i));
      dim.push_back(static_cast<size_t>(kernel::block_dim(v.back(), ang)));
      maxdim = std::max(maxdim, dim.back());
    }
    nbf = b.nbf();
  }
  size_t size() const { return v.size(); }
  /// Relative cost weight of a shell; the estimated cost of a shell tuple is the product of its shells'
  /// weights (drv::shell_cost, fitted to measured kernel times: ~1.7x per unit of angular momentum,
  /// about linear in the primitives plus a per-contraction overhead).
  double cost(size_t i) const { return drv::shell_cost(v[i]); }
  size_t offset_end(size_t k) const { return k < v.size() ? v[k].offset : nbf; }
};

void require_same_angular(const Shells& a, const Shells& b) {
  if (a.ang != b.ang)
    throw std::invalid_argument("bite: bases combined in one call must have the same Angular (cartesian/spherical)");
}

void require_out(const double* out, size_t n) {
  if (n != 0 && out == nullptr) throw std::invalid_argument("bite: output pointer is null");
}

/// Effective screening threshold: 0 = screening off.
double screen_threshold(const ExecOptions& opt) {
  const Screening& s = opt.screening;
  return (s.enabled && s.threshold > 0.0 && std::isfinite(s.threshold)) ? s.threshold : 0.0;
}

struct Pair {
  unsigned i, j;
  double cost;
};

// all (i >= j) pairs of one basis, largest first
std::vector<Pair> make_pairs(const Shells& a) {
  std::vector<Pair> p;
  p.reserve(a.size() * (a.size() + 1) / 2);
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j <= i; ++j)
      p.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), a.cost(i) * a.cost(j)});
  std::stable_sort(p.begin(), p.end(), [](const Pair& x, const Pair& y) { return x.cost > y.cost; });
  return p;
}

// ---- pair / one-centre data built once, shared read-only ------------------------------------------

// Shell-pair data (kernel::ShellPairData) of every pair of `pairs`, built in parallel before the
// integral loop into one arena per thread (no workspace is shared; the data do not depend on which
// thread builds them, so neither does any integral). With want_q, the Schwarz factor Q of each pair is
// computed right after its data.
struct PairTable {
  std::vector<drv::PooledArena> arena;
  std::vector<kernel::ShellPairData> d;
  std::vector<double> q;
  PairTable(const Shells& O, const std::vector<Pair>& pairs, int nthreads, bool want_q, double omega)
      : d(pairs.size()), q(want_q ? pairs.size() : 0) {
    arena.resize(static_cast<size_t>(drv::resolve_threads(nthreads)));
    parallel_for(pairs.size(), nthreads, [&](size_t p, ThreadState& st) {
      d[p] = kernel::make_shell_pair_data(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, *arena[static_cast<size_t>(st.tid)]);
      if (want_q) q[p] = drv::schwarz_pair(d[p], omega, st.ws);
    });
  }
};

// One-centre (auxiliary) data of every shell of a basis (+ Schwarz factors on request).
struct OneCentreTable {
  std::vector<drv::PooledArena> arena;
  std::vector<kernel::ShellPairData> d;
  std::vector<double> q;
  OneCentreTable(const Shells& s, int nthreads, bool want_q, double omega) : d(s.size()), q(want_q ? s.size() : 0) {
    arena.resize(static_cast<size_t>(drv::resolve_threads(nthreads)));
    parallel_for(s.size(), nthreads, [&](size_t k, ThreadState& st) {
      d[k] = kernel::make_one_centre_data(s.v[k], s.ang, *arena[static_cast<size_t>(st.tid)]);
      if (want_q) q[k] = drv::schwarz_aux(d[k], omega, st.ws);
    });
  }
};

// ---- two-index drivers ---------------------------------------------------------------------------

// fn(ia, jb, ws, blk) fills blk[comp][a][b]. sym: a and b come from the same basis and every component
// of the operator is symmetric in (a, b); only i >= j is computed. skip(ia, jb): block is an exact zero
// (screened). Tasks = (row i, range of j).
template <class Fn, class Skip>
void run2(const Shells& A, const Shells& B, bool sym, int ncomp, double* out, const ExecOptions& opt, Fn&& fn,
          Skip&& skip) {
  require_same_angular(A, B);
  const size_t na = A.nbf, nb = B.nbf, nc = static_cast<size_t>(ncomp);
  require_out(out, nc * na * nb);
  if (na == 0 || nb == 0) return;
  auto range = [&](size_t i) { return std::pair<size_t, size_t>(0, sym ? i + 1 : B.size()); };
  auto cost = [&](size_t i, size_t j) {
    const double c = A.cost(i) * B.cost(j);
    return skip(i, j) ? 1e-3 * c : c;
  };
  const std::vector<Task> tasks = plan_tasks(A.size(), opt.nthreads, range, cost);
  parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
    const Task tk = tasks[t];
    const size_t i = tk.row;
    const ShellView& sa = A.v[i];
    const size_t di = A.dim[i];
    for (size_t j = tk.begin; j < tk.end; ++j) {
      const ShellView& sb = B.v[j];
      const size_t dj = B.dim[j];
      st.blk.resize(nc * di * dj);
      double* blk = st.blk.data();
      const bool zero = skip(i, j);
      if (zero)
        std::fill(st.blk.begin(), st.blk.end(), 0.0);
      else
        fn(i, j, st.ws, blk);
      const bool diag = sym && i == j;
      for (size_t c = 0; c < nc; ++c) {
        double* b = blk + c * di * dj;
        if (diag)  // exact symmetry inside the diagonal block: lower triangle is the master
          for (size_t x = 0; x < di; ++x)
            for (size_t y = x + 1; y < dj; ++y) b[x * dj + y] = b[y * dj + x];
        double* o = out + c * na * nb;
        for (size_t x = 0; x < di; ++x) std::memcpy(o + (sa.offset + x) * nb + sb.offset, b + x * dj, dj * sizeof(double));
        if (sym && !diag)
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) o[(sb.offset + y) * nb + sa.offset + x] = b[x * dj + y];
      }
    }
  });
}

template <class Fn>
void run2(const Shells& A, const Shells& B, bool sym, int ncomp, double* out, const ExecOptions& opt, Fn&& fn) {
  run2(A, B, sym, ncomp, out, opt, fn, [](size_t, size_t) { return false; });
}

// (a|b) over all shell pairs, Schwarz-screened: |(P|Q)| <= Q_P Q_Q.
void run2_coulomb(const Shells& A, const Shells& B, bool sym, double* out, const ExecOptions& opt) {
  require_same_angular(A, B);
  if (A.nbf == 0 || B.nbf == 0) {
    require_out(out, 0);
    return;
  }
  require_out(out, A.nbf * B.nbf);
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;
  const OneCentreTable ta(A, opt.nthreads, scr, opt.omega);
  const OneCentreTable* tb_ptr = &ta;
  std::unique_ptr<OneCentreTable> tb_own;
  if (!sym) {
    tb_own = std::make_unique<OneCentreTable>(B, opt.nthreads, scr, opt.omega);
    tb_ptr = tb_own.get();
  }
  const OneCentreTable& tb = *tb_ptr;
  run2(
      A, B, sym, 1, out, opt,
      [&](size_t i, size_t j, Workspace& ws, double* o) { kernel::coulomb_2c(ta.d[i], tb.d[j], opt.omega, ws, o); },
      [&](size_t i, size_t j) { return scr && ta.q[i] * tb.q[j] < tau; });
}

// ---- three-index drivers ---------------------------------------------------------------------------

enum class Kind3 { Coulomb, Overlap };
enum class Layout3 { Dense, Packed, Pairs };

// Segment of one orbital pair's auxiliary range: shells [k0, k1) are computed, the rest of
// [cover_b, cover_e) is an exact zero (screened). The segments of a pair partition [0, nshell_aux).
struct Seg {
  std::uint32_t cover_b, cover_e, k0, k1;
  double cost;
};

constexpr size_t kSegShells = 8;  // computed auxiliary shells per segment (scheduling granularity)
// outputs of at least this size are written with streaming stores (simd::stream_copy)
constexpr size_t kStreamBytes = size_t{32} << 20;

struct ThreeCentre {
  const Shells& O;
  const Shells& X;
  Kind3 kind;
  Layout3 layout;
  const ExecOptions& opt;
  double tau;
  bool estimate;
  std::vector<Pair> pairs;  // rows: orbital shell pairs (i >= j)

  // Coulomb: Schwarz factors of the rows (exact or envelope upper bound), auxiliary one-centre data
  std::vector<double> qab;
  std::unique_ptr<OneCentreTable> aux;
  // Gaussian envelopes of every shell (screening on)
  std::vector<drv::Envelope> envO, envX;
  // groups of consecutive auxiliary shells on the same centre
  struct Group {
    std::uint32_t b, e;
    double qmax;          // max Q_P (Coulomb)
    drv::Envelope env;    // M max, alpha min of the group (overlap kind)
  };
  std::vector<Group> groups;
  // per row: segments
  std::vector<size_t> seg_begin;
  std::vector<Seg> segs;
  std::vector<std::uint8_t> significant;  // per row: at least one computed block

  ThreeCentre(const Shells& o, const Shells& x, Kind3 k, Layout3 l, const ExecOptions& op, std::vector<Pair> rows)
      : O(o), X(x), kind(k), layout(l), opt(op), tau(screen_threshold(op)),
        estimate(k == Kind3::Coulomb && op.screening.mode == Screening::Mode::Estimate), pairs(std::move(rows)) {
    const bool scr = tau > 0.0;
    const int nt = opt.nthreads;
    if (scr) {
      envO.resize(O.size());
      envX.resize(X.size());
      for (size_t i = 0; i < O.size(); ++i) envO[i] = drv::shell_envelope(O.v[i], O.ang);
      for (size_t k = 0; k < X.size(); ++k) envX[k] = drv::shell_envelope(X.v[k], X.ang);
    }
    if (kind == Kind3::Coulomb) {
      aux = std::make_unique<OneCentreTable>(X, nt, scr, opt.omega);
      // Schwarz factors of the orbital pairs: the envelope bound Q_env >= Q_ab is free; the exact Q_ab
      // (one diagonal (ab|ab) block) is computed only where it can change a screening decision, i.e.
      // Q_env max_P Q_P >= tau > Q_env min_P Q_P (Estimate mode: wherever Q_env max_P Q_P >= tau).
      std::vector<double> qenv;
      double qpmin = 0.0, qpmax = 0.0;
      if (scr) {
        qenv.resize(pairs.size());
        for (size_t p = 0; p < pairs.size(); ++p)
          qenv[p] = drv::schwarz_envelope(drv::pair_envelope(envO[pairs[p].i], envO[pairs[p].j]));
        if (!aux->q.empty()) {
          qpmin = *std::min_element(aux->q.begin(), aux->q.end());
          qpmax = *std::max_element(aux->q.begin(), aux->q.end());
        }
      }
      qab = std::move(qenv);
      if (scr)
        parallel_for(pairs.size(), nt, [&](size_t p, ThreadState& st) {
          if (!(qab[p] * qpmax >= tau && (estimate || qab[p] * qpmin < tau))) return;
          Workspace::Scope s(st.ws);
          const kernel::ShellPairData pd = kernel::make_shell_pair_data(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, st.ws);
          qab[p] = drv::schwarz_pair(pd, opt.omega, st.ws);
        });
    }
    // auxiliary groups
    for (size_t k = 0; k < X.size();) {
      size_t e = k + 1;
      const double* c = X.v[k].center;
      while (e < X.size() && X.v[e].center[0] == c[0] && X.v[e].center[1] == c[1] && X.v[e].center[2] == c[2]) ++e;
      Group g{static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(e), 0.0, {}};
      if (scr && kind == Kind3::Coulomb)
        for (size_t m = k; m < e; ++m) g.qmax = std::max(g.qmax, aux->q[m]);
      if (scr && kind == Kind3::Overlap) {
        g.env = envX[k];
        for (size_t m = k; m < e; ++m) {
          g.env.M = std::max(g.env.M, envX[m].M);
          g.env.alpha = std::min(g.env.alpha, envX[m].alpha);
        }
      }
      groups.push_back(g);
      k = e;
    }
    build_segments();
  }

  double block_cost(size_t r, size_t k) const {
    return pairs[r].cost * X.cost(k);
  }

  // survivors of row r as runs [runs[2t], runs[2t+1])
  void survivors(size_t r, std::vector<std::uint32_t>& runs) const {
    runs.clear();
    const size_t nk = X.size();
    if (tau <= 0.0) {
      if (nk) {
        runs.push_back(0u);
        runs.push_back(static_cast<std::uint32_t>(nk));
      }
      return;
    }
    const Pair& pr = pairs[r];
    const drv::PairEnvelope pe = drv::pair_envelope(envO[pr.i], envO[pr.j]);
    const double qab = kind == Kind3::Coulomb ? this->qab[r] : 0.0;
    auto push = [&](size_t k) {
      if (!runs.empty() && runs.back() == k) {
        runs.back() = static_cast<std::uint32_t>(k + 1);
      } else {
        runs.push_back(static_cast<std::uint32_t>(k));
        runs.push_back(static_cast<std::uint32_t>(k + 1));
      }
    };
    for (const Group& g : groups) {
      if (kind == Kind3::Coulomb) {
        if (qab * g.qmax < tau) continue;
        for (size_t k = g.b; k < g.e; ++k) {
          const double qp = aux->q[k];
          if (qab * qp < tau) continue;
          if (estimate && drv::estimate_3c(pe, qab, envX[k], qp, opt.omega, tau) < tau) continue;
          push(k);
        }
      } else {
        if (drv::overlap3_bound(pe, g.env) < tau) continue;
        for (size_t k = g.b; k < g.e; ++k)
          if (drv::overlap3_bound(pe, envX[k]) >= tau) push(k);
      }
    }
  }

  // segments of row r from its survivor runs; emit(Seg) for each (no allocation)
  template <class Emit>
  void segments_of(size_t r, const std::vector<std::uint32_t>& runs, Emit&& emit) const {
    const std::uint32_t nk = static_cast<std::uint32_t>(X.size());
    const double zc = 1e-3 * pairs[r].cost;  // cost of zero-filling one auxiliary shell
    auto finish = [&](Seg s) {
      double c = zc * static_cast<double>((s.cover_e - s.cover_b) - (s.k1 - s.k0));
      for (std::uint32_t k = s.k0; k < s.k1; ++k) c += block_cost(r, k);
      s.cost = std::max(c, zc);
      emit(s);
    };
    if (runs.empty()) {
      finish(Seg{0u, nk, 0u, 0u, 0.0});
      return;
    }
    std::uint32_t cover = 0;
    bool have = false;
    Seg pending{};
    for (size_t t = 0; t < runs.size(); t += 2)
      for (std::uint32_t k = runs[t]; k < runs[t + 1]; k += static_cast<std::uint32_t>(kSegShells)) {
        const std::uint32_t e = std::min<std::uint32_t>(runs[t + 1], k + static_cast<std::uint32_t>(kSegShells));
        if (have) finish(pending);
        pending = Seg{cover, e, k, e, 0.0};
        cover = e;
        have = true;
      }
    pending.cover_e = nk;
    finish(pending);
  }

  void build_segments() {
    const size_t nr = pairs.size();
    significant.assign(nr, 0);
    seg_begin.assign(nr + 1, 0);
    parallel_for(nr, opt.nthreads, [&](size_t r, ThreadState& st) {
      survivors(r, st.ibuf);
      size_t c = 0;
      segments_of(r, st.ibuf, [&](const Seg&) { ++c; });
      seg_begin[r + 1] = c;
      significant[r] = st.ibuf.empty() ? 0 : 1;
    });
    for (size_t r = 0; r < nr; ++r) seg_begin[r + 1] += seg_begin[r];
    segs.resize(seg_begin[nr]);
    parallel_for(nr, opt.nthreads, [&](size_t r, ThreadState& st) {
      survivors(r, st.ibuf);
      size_t k = seg_begin[r];
      segments_of(r, st.ibuf, [&](const Seg& s) { segs[k++] = s; });
    });
  }

  // pair_off: Pairs layout, offset (doubles) of row r's block
  void run(double* out, const std::vector<size_t>& pair_off) const {
    const size_t n = O.nbf, m = X.nbf;
    size_t total = 0;
    if (layout == Layout3::Dense)
      total = n * n * m;
    else if (layout == Layout3::Packed)
      total = n * (n + 1) / 2 * m;
    else
      for (const Pair& p : pairs) total += O.dim[p.i] * O.dim[p.j] * m;
    const bool stream = total * sizeof(double) >= kStreamBytes;
    const std::vector<Task> tasks = plan_tasks(
        pairs.size(), opt.nthreads, [&](size_t r) { return std::pair<size_t, size_t>(seg_begin[r], seg_begin[r + 1]); },
        [&](size_t, size_t s) { return segs[s].cost; });
    parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
      const Task tk = tasks[t];
      const size_t r = tk.row;
      const Pair pr = pairs[r];
      const ShellView& sa = O.v[pr.i];
      const ShellView& sb = O.v[pr.j];
      const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
      const bool diag = pr.i == pr.j;
      const size_t kb = segs[tk.begin].cover_b, ke = segs[tk.end - 1].cover_e;
      const size_t col0 = X.offset_end(kb), ncols = X.offset_end(ke) - col0;
      st.buf.resize(drow * ncols);
      double* buf = st.buf.data();
      auto zero_cols = [&](size_t k0, size_t k1) {
        if (k0 >= k1) return;
        const size_t c0 = X.offset_end(k0) - col0, w = X.offset_end(k1) - X.offset_end(k0);
        for (size_t row = 0; row < drow; ++row) std::memset(buf + row * ncols + c0, 0, w * sizeof(double));
      };
      Workspace::Scope scope(st.ws);
      // pair data built once per task (into the thread's workspace, reused: no fresh memory)
      kernel::OverlapPairData opd{};
      kernel::ShellPairData cpd{};
      bool have_pd = false;
      // Coulomb: all computed auxiliary shells of the task go to ONE batched kernel call (list entry),
      // which writes straight into buf (row stride ncols); list arrays live in the thread's workspace
      const kernel::ShellPairData** clist = nullptr;
      size_t* coff = nullptr;
      size_t nlist = 0;
      if (kind == Kind3::Coulomb) {
        clist = reinterpret_cast<const kernel::ShellPairData**>(st.ws.alloc(ke - kb));
        coff = reinterpret_cast<size_t*>(st.ws.alloc(ke - kb));
      }
      for (size_t s = tk.begin; s < tk.end; ++s) {
        const Seg& sg = segs[s];
        if (sg.k0 == sg.k1) {
          zero_cols(sg.cover_b, sg.cover_e);
          continue;
        }
        zero_cols(sg.cover_b, sg.k0);
        zero_cols(sg.k1, sg.cover_e);
        if (!have_pd) {
          if (kind == Kind3::Overlap)
            opd = kernel::make_overlap_pair_data(sa, sb, O.ang, st.ws);
          else
            cpd = kernel::make_shell_pair_data(sa, sb, O.ang, st.ws);
          have_pd = true;
        }
        if (kind == Kind3::Coulomb) {
          for (size_t k = sg.k0; k < sg.k1; ++k, ++nlist) {
            clist[nlist] = &aux->d[k];
            coff[nlist] = X.v[k].offset - col0;
          }
          continue;
        }
        kernel::overlap_3c(opd, std::span<const ShellView>(X.v).subspan(sg.k0, sg.k1 - sg.k0), ncols,
                           st.ws, buf + (X.v[sg.k0].offset - col0));
      }
      if (nlist > 0)
        kernel::coulomb_3c(cpd, std::span<const kernel::ShellPairData* const>(clist, nlist), coff, ncols, opt.omega,
                           st.ws, buf);
      if (diag)  // exact symmetry in (mu, nu): lower triangle is the master
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y) std::memcpy(buf + (x * dj + y) * ncols, buf + (y * dj + x) * ncols, ncols * sizeof(double));
      // write-once output much larger than the caches: streaming stores (full lines only, bit-identical values)
      auto put = [&](double* dst, const double* src, size_t cnt) {
        if (stream)
          simd::stream_copy(dst, src, cnt);
        else
          std::memcpy(dst, src, cnt * sizeof(double));
      };
      switch (layout) {
        case Layout3::Dense:
          for (size_t x = 0; x < di; ++x) {
            const double* src = buf + x * dj * ncols;
            if (ncols == m)  // rows (mu, nu..nu+dj) are contiguous in the output
              put(out + ((sa.offset + x) * n + sb.offset) * m, src, dj * m);
            else
              for (size_t y = 0; y < dj; ++y) put(out + ((sa.offset + x) * n + sb.offset + y) * m + col0, src + y * ncols, ncols);
            if (!diag)
              for (size_t y = 0; y < dj; ++y) put(out + ((sb.offset + y) * n + sa.offset + x) * m + col0, src + y * ncols, ncols);
          }
          break;
        case Layout3::Packed:
          for (size_t x = 0; x < di; ++x) {
            const size_t mu = sa.offset + x;
            const size_t ymax = diag ? x + 1 : dj;
            if (ncols == m)  // pairs (mu, nu..) are consecutive in the packed layout
              put(out + packed_pair_index(mu, sb.offset) * m, buf + x * dj * ncols, ymax * m);
            else
              for (size_t y = 0; y < ymax; ++y)
                put(out + (packed_pair_index(mu, sb.offset + y)) * m + col0, buf + (x * dj + y) * ncols, ncols);
          }
          break;
        case Layout3::Pairs: {
          double* base = out + pair_off[r];
          if (ncols == m)
            put(base, buf, drow * m);
          else
            for (size_t row = 0; row < drow; ++row) put(base + row * m + col0, buf + row * ncols, ncols);
          break;
        }
      }
      if (stream) simd::stream_fence();
    });
  }
};

void run3(const Basis& orb, const Basis& aux, Kind3 kind, Layout3 layout, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_out(out, layout == Layout3::Dense ? n * n * m : n * (n + 1) / 2 * m);
  if (n == 0 || m == 0) return;
  const ThreeCentre tc(O, X, kind, layout, opt, make_pairs(O));
  tc.run(out, {});
}

std::vector<ShellPair> significant_pairs3(const Basis& orb, const Basis& aux, Kind3 kind, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  std::vector<ShellPair> r;
  if (O.size() == 0) return r;
  if (X.size() == 0) return r;
  const ThreeCentre tc(O, X, kind, Layout3::Pairs, opt, make_pairs(O));
  for (size_t p = 0; p < tc.pairs.size(); ++p)
    if (tc.significant[p]) r.push_back({tc.pairs[p].i, tc.pairs[p].j});
  std::sort(r.begin(), r.end(), [](const ShellPair& a, const ShellPair& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; });
  return r;
}

void pairs3(const Basis& orb, const Basis& aux, Kind3 kind, std::span<const ShellPair> list, double* out,
            const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  std::vector<Pair> rows;
  std::vector<size_t> off;
  rows.reserve(list.size());
  off.reserve(list.size());
  size_t total = 0;
  for (const ShellPair& p : list) {
    if (p.i >= O.size() || p.j > p.i) throw std::invalid_argument("bite: shell pair list entry needs j <= i < nshell");
    rows.push_back({p.i, p.j, O.cost(p.i) * O.cost(p.j)});
    off.push_back(total);
    total += O.dim[p.i] * O.dim[p.j] * X.nbf;
  }
  require_out(out, total);
  if (total == 0) return;
  const ThreeCentre tc(O, X, kind, Layout3::Pairs, opt, std::move(rows));
  tc.run(out, off);
}

// ---- four-index driver ---------------------------------------------------------------------------

void canonicalise4(const double* src, double* dst, size_t di, size_t dj, size_t dk, size_t dl, bool ij, bool kl, bool pq) {
  // Replace every element by the representative of its permutation orbit (lower triangle of each
  // equal-shell pair, larger bra pair first), so that all symmetric partners get identical values.
  for (size_t a = 0; a < di; ++a)
    for (size_t b = 0; b < dj; ++b)
      for (size_t c = 0; c < dk; ++c)
        for (size_t d = 0; d < dl; ++d) {
          size_t A = a, B = b, C = c, D = d;
          if (ij && A < B) std::swap(A, B);
          if (kl && C < D) std::swap(C, D);
          if (pq && A * dj + B < C * dl + D) {
            std::swap(A, C);
            std::swap(B, D);
          }
          dst[((a * dj + b) * dk + c) * dl + d] = src[((A * dj + B) * dk + C) * dl + D];
        }
}

// Writes a (canonicalised) quartet block b[a][b][c][d] to its 8 permutation-symmetric places of the
// dense n^4 tensor. Each place is written as its own sub-block in output order (last index fastest),
// so all stores are contiguous runs; places that coincide (equal shells, i.e. a canonicalised block
// with the corresponding symmetry) are written once.
void scatter4(double* out, size_t n, const double* blk, std::array<size_t, 4> dim, std::array<size_t, 4> off) {
  const size_t stride[4] = {dim[1] * dim[2] * dim[3], dim[2] * dim[3], dim[3], 1};
  // output slot order -> block axis (a=0, b=1, c=2, d=3)
  static constexpr int perm[8][4] = {{0, 1, 2, 3}, {1, 0, 2, 3}, {0, 1, 3, 2}, {1, 0, 3, 2},
                                     {2, 3, 0, 1}, {3, 2, 0, 1}, {2, 3, 1, 0}, {3, 2, 1, 0}};
  size_t sig[8][4];
  for (int p = 0; p < 8; ++p) {
    for (int s = 0; s < 4; ++s) sig[p][s] = off[static_cast<size_t>(perm[p][s])];
    bool dup = false;
    for (int q = 0; q < p && !dup; ++q)
      dup = sig[q][0] == sig[p][0] && sig[q][1] == sig[p][1] && sig[q][2] == sig[p][2] && sig[q][3] == sig[p][3];
    if (dup) continue;
    const size_t x0 = static_cast<size_t>(perm[p][0]), x1 = static_cast<size_t>(perm[p][1]),
                 x2 = static_cast<size_t>(perm[p][2]), x3 = static_cast<size_t>(perm[p][3]);
    const size_t n0 = dim[x0], n1 = dim[x1], n2 = dim[x2], n3 = dim[x3];
    const size_t s0 = stride[x0], s1 = stride[x1], s2 = stride[x2], s3 = stride[x3];
    for (size_t u0 = 0; u0 < n0; ++u0)
      for (size_t u1 = 0; u1 < n1; ++u1) {
        double* row01 = out + ((sig[p][0] + u0) * n + sig[p][1] + u1) * n * n;
        const double* src01 = blk + u0 * s0 + u1 * s1;
        for (size_t u2 = 0; u2 < n2; ++u2) {
          double* dst = row01 + (sig[p][2] + u2) * n + sig[p][3];
          const double* src = src01 + u2 * s2;
          for (size_t u3 = 0; u3 < n3; ++u3) dst[u3] = src[u3 * s3];  // short runs: no memcpy call
        }
      }
  }
}

// Packed-block scratch buffer of coulomb_4c, kept for the next call up to kKeep4c bytes: releasing (and
// first touching) a buffer of hundreds of MB costs the OS 10-20 ms (page faults, TLB shoot-downs on every
// core that touched it), about 10-25 % of a multi-threaded call. One buffer is cached per process; a
// concurrent call allocates its own.
constexpr size_t kKeep4c = size_t{512} << 20;
class ScratchCache {
 public:
  /// a buffer of at least n doubles (cached or new; nullptr if the allocation fails); cap = its size
  std::unique_ptr<double[]> take(size_t n, size_t& cap) {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (buf_ && cap_ >= n) {
        cap = cap_;
        cap_ = 0;
        return std::move(buf_);
      }
      buf_.reset();
      cap_ = 0;
    }
    cap = n;
    return std::unique_ptr<double[]>(new (std::nothrow) double[n]);
  }
  void give(std::unique_ptr<double[]> p, size_t cap) {
    if (!p || cap * sizeof(double) > kKeep4c) return;
    std::lock_guard<std::mutex> lk(m_);
    if (!buf_ || cap_ < cap) {
      buf_ = std::move(p);
      cap_ = cap;
    }
  }
  void clear() {
    std::unique_ptr<double[]> drop;
    std::lock_guard<std::mutex> lk(m_);
    drop = std::move(buf_);
    cap_ = 0;
  }
  size_t held() {
    std::lock_guard<std::mutex> lk(m_);
    return buf_ ? cap_ : 0;
  }

 private:
  std::mutex m_;
  std::unique_ptr<double[]> buf_;
  size_t cap_ = 0;
};
// test hook (drv::force_4c_fallback): behave as if the packed scratch buffer could not be allocated
std::atomic<bool> g_force_4c_fallback{false};

ScratchCache& scratch4() {
  static ScratchCache c;
  return c;
}

// Unique quartets (bra pair p, ket pair q <= p, natural pair order ij = i(i+1)/2 + j).
// Schwarz: |(ab|cd)| <= Q_ab Q_cd; screened quartets are exact zeros at all 8 positions.
//
// Two phases (the 8-fold scatter of every block straight into the n^4 tensor writes short runs all over
// it -- partial cache lines, one TLB miss per run -- and cost more than the integrals themselves):
//   1. every unique (canonicalised) quartet block is computed into a packed buffer (blocks of bra row p
//      contiguous, ket q ascending), each task writing one contiguous piece;
//   2. the dense tensor is assembled slab by slab: task (bra pair P = {a, b}, range of shells c) gathers
//      out[a][b][c][:] (and the identical out[b][a][c][:]) from the packed blocks (P, Q) / (Q, P) of all
//      ket pairs Q = {c, d} and writes it as contiguous rows (streaming stores for large tensors).
// Phase 2 only copies, so every element is the canonical value of its permutation orbit (exact
// symmetry) and the result is bit-identical for every thread count and schedule. If the packed buffer
// (about nbf^4 / 8 doubles) cannot be allocated, the blocks are scattered directly (no extra memory).
void run4(const Shells& O, double* out, double omega, const ExecOptions& opt) {
  const size_t n = O.nbf;
  if (n > 65535) throw std::length_error("bite::coulomb_4c: nbf^4 elements exceed the addressable size");
  require_out(out, n * n * n * n);
  if (n == 0) return;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;
  std::vector<Pair> pairs;
  for (unsigned i = 0; i < O.size(); ++i)
    for (unsigned j = 0; j <= i; ++j) pairs.push_back({i, j, O.cost(i) * O.cost(j)});
  const size_t np = pairs.size(), ns = O.size();
  const PairTable tab(O, pairs, opt.nthreads, scr, omega);
  auto skip = [&](size_t p, size_t q) { return scr && tab.q[p] * tab.q[q] < tau; };
  auto qcost = [&](size_t p, size_t q) {
    const double c = pairs[p].cost * pairs[q].cost;
    return skip(p, q) ? 1e-3 * c : c;
  };
  // block (p, q) into dst, canonicalised (all symmetric partners inside the block identical)
  auto compute = [&](size_t p, size_t q, ThreadState& st, double* dst) {
    const Pair bra = pairs[p], ket = pairs[q];
    const size_t di = O.dim[bra.i], dj = O.dim[bra.j], dk = O.dim[ket.i], dl = O.dim[ket.j];
    const size_t len = di * dj * dk * dl;
    if (skip(p, q)) {
      std::fill(dst, dst + len, 0.0);
      return;
    }
    const bool ij = bra.i == bra.j, kl = ket.i == ket.j, pq = p == q;
    if (!(ij || kl || pq)) {
      kernel::coulomb_4c(tab.d[p], tab.d[q], omega, st.ws, dst);
      return;
    }
    st.blk.resize(len);
    kernel::coulomb_4c(tab.d[p], tab.d[q], omega, st.ws, st.blk.data());
    canonicalise4(st.blk.data(), dst, di, dj, dk, dl, ij, kl, pq);
  };

  // packed layout: block (p, q <= p) at rowoff[p] + pdim[p] * cum[q]
  std::vector<size_t> pdim(np), cum(np + 1, 0), rowoff(np + 1, 0);
  for (size_t p = 0; p < np; ++p) {
    pdim[p] = O.dim[pairs[p].i] * O.dim[pairs[p].j];
    cum[p + 1] = cum[p] + pdim[p];
  }
  for (size_t p = 0; p < np; ++p) rowoff[p + 1] = rowoff[p] + pdim[p] * cum[p + 1];
  size_t pk_cap = 0;
  std::unique_ptr<double[]> pk =
      g_force_4c_fallback.load(std::memory_order_relaxed) ? nullptr : scratch4().take(rowoff[np], pk_cap);

  if (!pk) {  // direct 8-fold scatter
    const std::vector<Task> tasks = plan_tasks(
        np, opt.nthreads, [&](size_t p) { return std::pair<size_t, size_t>(0, p + 1); }, qcost, /*sort_by_cost=*/false);
    parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
      const Task tk = tasks[t];
      const size_t p = tk.row;
      const Pair bra = pairs[p];
      for (size_t q = tk.begin; q < tk.end; ++q) {
        const Pair ket = pairs[q];
        const size_t di = O.dim[bra.i], dj = O.dim[bra.j], dk = O.dim[ket.i], dl = O.dim[ket.j];
        st.tmp.resize(di * dj * dk * dl);
        compute(p, q, st, st.tmp.data());
        scatter4(out, n, st.tmp.data(), {di, dj, dk, dl},
                 {O.v[bra.i].offset, O.v[bra.j].offset, O.v[ket.i].offset, O.v[ket.j].offset});
      }
    });
    return;
  }

  // Both phases run in ONE task queue so that the compute-bound phase 1 and the memory-bound phase 2
  // overlap: rows are computed in descending order; slab P needs the rows P..np-1 (its blocks (P, Q <= P)
  // and (Q > P, P)) and is queued behind them with a lag of a few tasks per thread; a thread that gets a
  // slab whose rows are not complete yet waits (all rows it needs were handed out earlier, so the wait
  // always ends). Which thread does what never changes a value.
  const int nt = drv::resolve_threads(opt.nthreads);
  std::vector<Task> rows =
      plan_tasks(np, opt.nthreads, [&](size_t p) { return std::pair<size_t, size_t>(0, p + 1); }, qcost, false);
  std::reverse(rows.begin(), rows.end());  // descending rows
  const std::vector<Task> slabs = plan_tasks(
      np, opt.nthreads, [&](size_t) { return std::pair<size_t, size_t>(0, ns); },
      [&](size_t p, size_t c) { return static_cast<double>(pdim[p] * O.dim[c] * n); }, false);
  // queue entries: index into rows (>= 0) or -(1 + index into slabs)
  std::vector<std::ptrdiff_t> queue;
  queue.reserve(rows.size() + slabs.size());
  std::vector<int> pieces(np, 0);
  for (const Task& r : rows) ++pieces[r.row];
  {
    const size_t lag = 4 * static_cast<size_t>(nt);
    std::vector<size_t> release(np, SIZE_MAX);  // queue length after which the slabs of a row may follow
    size_t s = slabs.size();                     // slabs are in ascending row order: walk them from the back
    for (size_t k = 0; k < rows.size(); ++k) {
      queue.push_back(static_cast<std::ptrdiff_t>(k));
      if (k + 1 == rows.size() || rows[k + 1].row != rows[k].row) release[rows[k].row] = queue.size() + lag;
      while (s > 0 && release[slabs[s - 1].row] != SIZE_MAX && queue.size() >= release[slabs[s - 1].row])
        queue.push_back(-(1 + static_cast<std::ptrdiff_t>(--s)));
    }
    while (s > 0) queue.push_back(-(1 + static_cast<std::ptrdiff_t>(--s)));
  }
  std::vector<std::atomic<int>> left(np);
  for (size_t p = 0; p < np; ++p) left[p].store(pieces[p], std::memory_order_relaxed);
  std::vector<unsigned char> rowdone(np, 0);
  std::mutex front_mutex;
  std::atomic<size_t> frontier{np};  // every row >= frontier is complete
  std::atomic<bool> abort{false};
  auto row_finished = [&](size_t p) {
    std::lock_guard<std::mutex> lk(front_mutex);
    rowdone[p] = 1;
    size_t f = frontier.load(std::memory_order_relaxed);
    while (f > 0 && rowdone[f - 1]) --f;
    frontier.store(f, std::memory_order_release);
  };

  const bool stream = n * n * n * n * sizeof(double) >= kStreamBytes;
  auto put = [&](double* dst, const double* src, size_t cnt) {
    if (stream)
      simd::stream_copy(dst, src, cnt);
    else
      std::memcpy(dst, src, cnt * sizeof(double));
  };
  auto slab = [&](const Task& tk, ThreadState& st) {
    const size_t P = tk.row;
    while (frontier.load(std::memory_order_acquire) > P) {
      if (abort.load(std::memory_order_relaxed)) return;
      std::this_thread::yield();
    }
    const size_t a = pairs[P].i, b = pairs[P].j;
    const size_t da = O.dim[a], db = O.dim[b], oa = O.v[a].offset, ob = O.v[b].offset;
    for (size_t c = tk.begin; c < tk.end; ++c) {
      const size_t dc = O.dim[c], oc = O.v[c].offset;
      st.buf.resize(da * db * dc * n);
      double* buf = st.buf.data();  // [x in a][y in b][z in c][L]
      for (size_t d = 0; d < ns; ++d) {
        const size_t dd = O.dim[d], od = O.v[d].offset;
        const bool swcd = c < d;  // the stored ket pair is (d, c)
        const size_t Q = swcd ? d * (d + 1) / 2 + c : c * (c + 1) / 2 + d;
        const size_t dD = swcd ? dc : dd;  // last axis of the stored ket pair
        // element (x, y, z, w) of (ab|cd) = blk[x sx + y sy + z sz + w sw]
        const double* blk;
        size_t sx, sy, sz, sw;
        if (P >= Q) {  // block (P, Q): [a][b][C][D]
          blk = pk.get() + rowoff[P] + pdim[P] * cum[Q];
          sx = db * pdim[Q];
          sy = pdim[Q];
          sz = swcd ? 1 : dD;
          sw = swcd ? dD : 1;
        } else {  // block (Q, P): [C][D][a][b]
          blk = pk.get() + rowoff[Q] + pdim[Q] * cum[P];
          sx = db;
          sy = 1;
          sz = (swcd ? 1 : dD) * pdim[P];
          sw = (swcd ? dD : 1) * pdim[P];
        }
        // short runs (dd <= 2 l + 1): plain loops, no memcpy calls
        double* dst = buf + od;
        for (size_t x = 0; x < da; ++x)
          for (size_t y = 0; y < db; ++y) {
            const double* src = blk + x * sx + y * sy;
            if (sw == 1) {
              for (size_t z = 0; z < dc; ++z, dst += n, src += sz)
                for (size_t w = 0; w < dd; ++w) dst[w] = src[w];
            } else {
              for (size_t z = 0; z < dc; ++z, dst += n, src += sz)
                for (size_t w = 0; w < dd; ++w) dst[w] = src[w * sw];
            }
          }
      }
      for (size_t x = 0; x < da; ++x)
        for (size_t y = 0; y < db; ++y) {
          const double* src = buf + (x * db + y) * dc * n;
          put(out + (((oa + x) * n + ob + y) * n + oc) * n, src, dc * n);
          if (a != b) put(out + (((ob + y) * n + oa + x) * n + oc) * n, src, dc * n);
        }
    }
    if (stream) simd::stream_fence();
  };
  parallel_tasks(queue.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
    const std::ptrdiff_t e = queue[t];
    if (e < 0) {
      slab(slabs[static_cast<size_t>(-(e + 1))], st);
      return;
    }
    const Task tk = rows[static_cast<size_t>(e)];
    try {
      for (size_t q = tk.begin; q < tk.end; ++q) compute(tk.row, q, st, pk.get() + rowoff[tk.row] + pdim[tk.row] * cum[q]);
    } catch (...) {
      abort.store(true);
      throw;
    }
    if (left[tk.row].fetch_sub(1, std::memory_order_acq_rel) == 1) row_finished(tk.row);
  });
  scratch4().give(std::move(pk), pk_cap);
}

}  // namespace

// =================================================================================================
// public pointer API
// =================================================================================================

void overlap(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt,
       [&](size_t i, size_t j, Workspace& ws, double* o) { kernel::overlap(S.v[i], S.v[j], S.ang, ws, o); });
}

void overlap(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt) {
  const Shells A(bra), B(ket);
  run2(A, B, false, 1, out, opt,
       [&](size_t i, size_t j, Workspace& ws, double* o) { kernel::overlap(A.v[i], B.v[j], A.ang, ws, o); });
}

void kinetic(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt,
       [&](size_t i, size_t j, Workspace& ws, double* o) { kernel::kinetic(S.v[i], S.v[j], S.ang, ws, o); });
}

void nuclear(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::nuclear(S.v[i], S.v[j], charges, S.ang, ws, o);
  });
}

void multipole(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
               const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("bite::multipole: order must be in [0, 4]");
  const Shells S(basis);
  run2(S, S, true, kernel::multipole_ncomp(order), out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::multipole(S.v[i], S.v[j], origin.data(), order, S.ang, ws, o);
  });
}

void coulomb_2c(const Basis& aux, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_2c");
  const Shells S(aux);
  run2_coulomb(S, S, true, out, opt);
}

void coulomb_2c(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_2c");
  const Shells A(bra), B(ket);
  run2_coulomb(A, B, false, out, opt);
}

void coulomb_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_3c");
  run3(orb, aux, Kind3::Coulomb, Layout3::Dense, out, opt);
}

void overlap_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::overlap_3c");
  run3(orb, aux, Kind3::Overlap, Layout3::Dense, out, opt);
}

void coulomb_3c_packed(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_3c_packed");
  run3(orb, aux, Kind3::Coulomb, Layout3::Packed, out, opt);
}

void overlap_3c_packed(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::overlap_3c_packed");
  run3(orb, aux, Kind3::Overlap, Layout3::Packed, out, opt);
}

std::vector<ShellPair> coulomb_3c_significant_pairs(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_3c_significant_pairs");
  return significant_pairs3(orb, aux, Kind3::Coulomb, opt);
}

std::vector<ShellPair> overlap_3c_significant_pairs(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::overlap_3c_significant_pairs");
  return significant_pairs3(orb, aux, Kind3::Overlap, opt);
}

std::size_t pair_blocks_size(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs) {
  size_t total = 0;
  for (const ShellPair& p : pairs) {
    if (p.i >= orb.nshell() || p.j > p.i) throw std::invalid_argument("bite: shell pair list entry needs j <= i < nshell");
    const auto block = detail::result_size({static_cast<size_t>(orb.shell(p.i).nfunc),
                                            static_cast<size_t>(orb.shell(p.j).nfunc), aux.nbf()});
    if (total > std::numeric_limits<size_t>::max() - block) throw std::bad_alloc();
    total += block;
  }
  return total;
}

void coulomb_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs, double* out,
                      const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_3c_pairs");
  pairs3(orb, aux, Kind3::Coulomb, pairs, out, opt);
}

void overlap_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs, double* out,
                      const ExecOptions& opt) {
  drv::check_screening(opt.screening, "bite::overlap_3c_pairs");
  pairs3(orb, aux, Kind3::Overlap, pairs, out, opt);
}

void coulomb_4c(const Basis& orb, double* out, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_4c");
  const Shells O(orb);
  run4(O, out, opt.omega, opt);
}

// =================================================================================================
// vector-returning overloads
// =================================================================================================

std::vector<double> overlap(const Basis& basis, const ExecOptions& opt) {
  auto r = detail::result_buffer({basis.nbf(), basis.nbf()});
  overlap(basis, r.data(), opt);
  return r;
}
std::vector<double> overlap(const Basis& bra, const Basis& ket, const ExecOptions& opt) {
  auto r = detail::result_buffer({bra.nbf(), ket.nbf()});
  overlap(bra, ket, r.data(), opt);
  return r;
}
std::vector<double> kinetic(const Basis& basis, const ExecOptions& opt) {
  auto r = detail::result_buffer({basis.nbf(), basis.nbf()});
  kinetic(basis, r.data(), opt);
  return r;
}
std::vector<double> nuclear(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt) {
  auto r = detail::result_buffer({basis.nbf(), basis.nbf()});
  nuclear(basis, charges, r.data(), opt);
  return r;
}
std::vector<double> multipole(const Basis& basis, const std::array<double, 3>& origin, int order,
                              const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("bite::multipole: order must be in [0, 4]");
  auto r = detail::result_buffer({static_cast<size_t>(kernel::multipole_ncomp(order)), basis.nbf(), basis.nbf()});
  multipole(basis, origin, order, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c(const Basis& aux, const ExecOptions& opt) {
  auto r = detail::result_buffer({aux.nbf(), aux.nbf()});
  coulomb_2c(aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c(const Basis& bra, const Basis& ket, const ExecOptions& opt) {
  auto r = detail::result_buffer({bra.nbf(), ket.nbf()});
  coulomb_2c(bra, ket, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  auto r = detail::result_buffer({orb.nbf(), orb.nbf(), aux.nbf()});
  coulomb_3c(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  auto r = detail::result_buffer({orb.nbf(), orb.nbf(), aux.nbf()});
  overlap_3c(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_packed(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  auto r = detail::result_buffer({detail::triangle_size(orb.nbf()), aux.nbf()});
  coulomb_3c_packed(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c_packed(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  auto r = detail::result_buffer({detail::triangle_size(orb.nbf()), aux.nbf()});
  overlap_3c_packed(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs,
                                     const ExecOptions& opt) {
  auto r = detail::result_buffer({pair_blocks_size(orb, aux, pairs)});
  coulomb_3c_pairs(orb, aux, pairs, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c_pairs(const Basis& orb, const Basis& aux, std::span<const ShellPair> pairs,
                                     const ExecOptions& opt) {
  auto r = detail::result_buffer({pair_blocks_size(orb, aux, pairs)});
  overlap_3c_pairs(orb, aux, pairs, r.data(), opt);
  return r;
}
std::vector<double> coulomb_4c(const Basis& orb, const ExecOptions& opt) {
  if (orb.nbf() > 65535) throw std::length_error("bite::coulomb_4c: nbf^4 elements exceed the addressable size");
  const auto n = orb.nbf();
  auto r = detail::result_buffer({n, n, n, n});
  coulomb_4c(orb, r.data(), opt);
  return r;
}

// ---- memory kept between calls --------------------------------------------------------------------
void release_memory() {
  drv::detail::release_thread_states();
  drv::detail::ArenaPool::get().clear();
  scratch4().clear();
  la::release_buffers();  // MKL's idle per-thread buffers from the dense linear algebra (b_tensor, fits)
}

void drv::force_4c_fallback(bool on) { g_force_4c_fallback.store(on); }

std::size_t drv::retained_bytes() {
  return sizeof(double) *
         (drv::detail::thread_states_held() + drv::detail::ArenaPool::get().held() + scratch4().held());
}

}  // namespace bite
