// Whole-tensor drivers: unique shell tuples (largest first) are handed out dynamically to an OpenMP
// team, each thread owns a kernel Workspace and block buffers, results are scattered into the
// caller's tensor together with all symmetric partners.
#include "gtoint/drivers.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtoint/config.hpp"
#include "integrals/kernels.hpp"

#if GTOINT_HAVE_OPENMP
#include <omp.h>
#endif

namespace gtoint {
namespace {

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
  double cost(size_t i) const {
    const ShellView& s = v[i];
    return static_cast<double>(s.nprim) * static_cast<double>(dim[i]) * static_cast<double>(2 * s.l + 1);
  }
};

void require_same_angular(const Shells& a, const Shells& b) {
  if (a.ang != b.ang)
    throw std::invalid_argument("gtoint: bases combined in one call must have the same Angular (cartesian/spherical)");
}

void require_out(const double* out, size_t n) {
  if (n != 0 && out == nullptr) throw std::invalid_argument("gtoint: output pointer is null");
}

struct Pair {
  unsigned i, j;
  double cost;
};

// all (i >= j) pairs of one basis, or all (i, j) of two bases, largest first
std::vector<Pair> make_pairs(const Shells& a, const Shells& b, bool triangular) {
  std::vector<Pair> p;
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < (triangular ? i + 1 : b.size()); ++j)
      p.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), a.cost(i) * b.cost(j) *
                                                                          (a.v[i].l + b.v[j].l + 1)});
  std::stable_sort(p.begin(), p.end(), [](const Pair& x, const Pair& y) { return x.cost > y.cost; });
  return p;
}

std::vector<unsigned> order_by_cost(const Shells& s) {
  std::vector<unsigned> o(s.size());
  for (size_t i = 0; i < o.size(); ++i) o[i] = static_cast<unsigned>(i);
  std::stable_sort(o.begin(), o.end(), [&](unsigned x, unsigned y) { return s.cost(x) > s.cost(y); });
  return o;
}

// ---- parallel task loop --------------------------------------------------------------------------

struct ThreadState {
  Workspace ws;
  std::vector<double> blk, tmp;
};

template <class F>
void parallel_tasks(size_t ntasks, int nthreads, F&& f) {
  if (ntasks == 0) return;
  int nt = nthreads;
#if GTOINT_HAVE_OPENMP
  if (nt <= 0) nt = omp_get_max_threads();
#else
  nt = 1;
#endif
  if (nt < 1) nt = 1;
  if (static_cast<size_t>(nt) > ntasks) nt = static_cast<int>(std::min<size_t>(ntasks, INT_MAX));

  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr err;
  std::mutex err_mutex;
  auto work = [&]() {
    try {
      ThreadState st;
      while (!failed.load(std::memory_order_relaxed)) {
        const size_t t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= ntasks) break;
        f(t, st);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mutex);
      if (!err) err = std::current_exception();
      failed.store(true);
    }
  };
#if GTOINT_HAVE_OPENMP
  if (nt > 1) {
#pragma omp parallel num_threads(nt)
    work();
  } else {
    work();
  }
#else
  work();
#endif
  if (err) std::rethrow_exception(err);
}

// ---- two-index drivers ---------------------------------------------------------------------------

// fn(a, b, ws, blk) fills blk[comp][a][b]. sym: a and b come from the same basis and every component
// of the operator is symmetric in (a, b); only i >= j is computed.
template <class Fn>
void run2(const Shells& A, const Shells& B, bool sym, int ncomp, double* out, const ExecOptions& opt, Fn&& fn) {
  require_same_angular(A, B);
  const size_t na = A.nbf, nb = B.nbf, nc = static_cast<size_t>(ncomp);
  require_out(out, nc * na * nb);
  if (na == 0 || nb == 0) return;
  const std::vector<Pair> pairs = make_pairs(A, B, sym);
  parallel_tasks(pairs.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t];
    const ShellView& sa = A.v[pr.i];
    const ShellView& sb = B.v[pr.j];
    const size_t di = A.dim[pr.i], dj = B.dim[pr.j];
    st.blk.resize(nc * di * dj);
    double* blk = st.blk.data();
    fn(sa, sb, st.ws, blk);
    const bool diag = sym && pr.i == pr.j;
    for (size_t c = 0; c < nc; ++c) {
      double* b = blk + c * di * dj;
      if (diag)  // exact symmetry inside the diagonal block: lower triangle is the master
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y) b[x * dj + y] = b[y * dj + x];
      double* o = out + c * na * nb;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) o[(sa.offset + x) * nb + sb.offset + y] = b[x * dj + y];
      if (sym && !diag)
        for (size_t x = 0; x < di; ++x)
          for (size_t y = 0; y < dj; ++y) o[(sb.offset + y) * nb + sa.offset + x] = b[x * dj + y];
    }
  });
}

// ---- three-index drivers -------------------------------------------------------------------------

// fn(a, b, c, ws, blk) fills blk[a][b][c]; symmetric in (a, b), both from `orb`.
template <class Fn>
void run3(const Shells& O, const Shells& X, double* out, const ExecOptions& opt, Fn&& fn) {
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_out(out, n * n * m);
  if (n == 0 || m == 0) return;
  const std::vector<Pair> pairs = make_pairs(O, O, true);
  const std::vector<unsigned> korder = order_by_cost(X);
  const size_t nk = korder.size();
  parallel_tasks(pairs.size() * nk, opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t / nk];
    const unsigned k = korder[t % nk];
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const ShellView& sc = X.v[k];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j], dk = X.dim[k];
    st.blk.resize(di * dj * dk);
    double* b = st.blk.data();
    fn(sa, sb, sc, st.ws, b);
    const bool diag = pr.i == pr.j;
    if (diag)
      for (size_t x = 0; x < di; ++x)
        for (size_t y = x + 1; y < dj; ++y)
          for (size_t z = 0; z < dk; ++z) b[(x * dj + y) * dk + z] = b[(y * dj + x) * dk + z];
    for (size_t x = 0; x < di; ++x)
      for (size_t y = 0; y < dj; ++y) {
        const double* src = b + (x * dj + y) * dk;
        double* d1 = out + ((sa.offset + x) * n + sb.offset + y) * m + sc.offset;
        for (size_t z = 0; z < dk; ++z) d1[z] = src[z];
        if (!diag) {
          double* d2 = out + ((sb.offset + y) * n + sa.offset + x) * m + sc.offset;
          for (size_t z = 0; z < dk; ++z) d2[z] = src[z];
        }
      }
  });
}

// ---- Coulomb 2c / 3c drivers with shell-pair data -----------------------------------------------

// One-centre (auxiliary) data of every shell of a basis, built once and shared read-only by all
// threads (kernel::ShellPairData is a view into `arena`).
struct OneCentreTable {
  Workspace arena;
  std::vector<kernel::ShellPairData> d;
  explicit OneCentreTable(const Shells& s) {
    d.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) d.push_back(kernel::make_one_centre_data(s.v[i], s.ang, arena));
  }
};

// (a|b) over all shell pairs; fills out like run2.
void run2_coulomb(const Shells& A, const Shells& B, bool sym, double* out, const ExecOptions& opt) {
  require_same_angular(A, B);
  if (A.nbf == 0 || B.nbf == 0) {
    require_out(out, 0);
    return;
  }
  const OneCentreTable ta(A);
  const OneCentreTable* tb_ptr = &ta;
  std::unique_ptr<OneCentreTable> tb_own;
  if (&A != &B) {
    tb_own = std::make_unique<OneCentreTable>(B);
    tb_ptr = tb_own.get();
  }
  const OneCentreTable& tb = *tb_ptr;
  // index of each ShellView in A / B: run2 passes the views, map them back by address
  run2(A, B, sym, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    const size_t i = static_cast<size_t>(&a - A.v.data());
    const size_t j = static_cast<size_t>(&b - B.v.data());
    kernel::coulomb_2c(ta.d[i], tb.d[j], opt.omega, ws, o);
  });
}

// (ab|c): pair data of (a,b) built once per task and reused for all auxiliary shells of the task.
// Tasks = (pair, chunk of auxiliary shells); the chunking only balances the load, every block is
// computed by the same deterministic kernel call, so results do not depend on the thread count.
void run3_coulomb(const Shells& O, const Shells& X, double* out, const ExecOptions& opt) {
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_out(out, n * n * m);
  if (n == 0 || m == 0) return;
  const std::vector<Pair> pairs = make_pairs(O, O, true);
  const std::vector<unsigned> korder = order_by_cost(X);
  const size_t nk = korder.size();
  const OneCentreTable aux(X);
  int nt = opt.nthreads;
#if GTOINT_HAVE_OPENMP
  if (nt <= 0) nt = omp_get_max_threads();
#else
  nt = 1;
#endif
  if (nt < 1) nt = 1;
  // enough tasks for dynamic balancing (>= 8 per thread), but chunks of >= 8 auxiliary shells
  size_t nchunk = 1;
  if (nt > 1) {
    const size_t want = 8 * static_cast<size_t>(nt);
    nchunk = (want + pairs.size() - 1) / pairs.size();
    nchunk = std::min(nchunk, std::max<size_t>(1, nk / 8));
  }
  const size_t chunk = (nk + nchunk - 1) / nchunk;
  nchunk = (nk + chunk - 1) / chunk;
  parallel_tasks(pairs.size() * nchunk, opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t / nchunk];
    const size_t c0 = (t % nchunk) * chunk, c1 = std::min(nk, c0 + chunk);
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j];
    const bool diag = pr.i == pr.j;
    Workspace::Scope scope(st.ws);
    const kernel::ShellPairData pd = kernel::make_shell_pair_data(sa, sb, O.ang, st.ws);
    for (size_t kk = c0; kk < c1; ++kk) {
      const unsigned k = korder[kk];
      const ShellView& sc = X.v[k];
      const size_t dk = X.dim[k];
      st.blk.resize(di * dj * dk);
      double* b = st.blk.data();
      kernel::coulomb_3c(pd, aux.d[k], opt.omega, st.ws, b);
      if (diag)
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y)
            for (size_t z = 0; z < dk; ++z) b[(x * dj + y) * dk + z] = b[(y * dj + x) * dk + z];
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const double* src = b + (x * dj + y) * dk;
          double* d1 = out + ((sa.offset + x) * n + sb.offset + y) * m + sc.offset;
          for (size_t z = 0; z < dk; ++z) d1[z] = src[z];
          if (!diag) {
            double* d2 = out + ((sb.offset + y) * n + sa.offset + x) * m + sc.offset;
            for (size_t z = 0; z < dk; ++z) d2[z] = src[z];
          }
        }
    }
  });
}

// ---- four-index driver ---------------------------------------------------------------------------

void canonicalise4(ThreadState& st, size_t di, size_t dj, size_t dk, size_t dl, bool ij, bool kl, bool pq) {
  // Replace every element by the representative of its permutation orbit (lower triangle of each
  // equal-shell pair, larger bra pair first), so that all symmetric partners get identical values.
  st.tmp = st.blk;
  const double* src = st.tmp.data();
  double* dst = st.blk.data();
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

// Shell-pair data (kernel::ShellPairData) of every pair of `pairs`, built once before the quartet loop
// and shared read-only by all threads afterwards. The build itself runs as parallel tasks; task t
// builds pairs t, t + nchunk, ... into its own arena, so no workspace is shared between threads and
// the data (hence every integral) does not depend on the thread count.
struct PairTable {
  std::vector<std::unique_ptr<Workspace>> arena;
  std::vector<kernel::ShellPairData> d;
  PairTable(const Shells& O, const std::vector<Pair>& pairs, int nthreads) : d(pairs.size()) {
    const size_t np = pairs.size();
    const size_t nchunk = std::min<size_t>(np, 64);
    arena.resize(nchunk);
    for (auto& a : arena) a = std::make_unique<Workspace>();
    parallel_tasks(nchunk, nthreads, [&](size_t t, ThreadState&) {
      for (size_t p = t; p < np; p += nchunk)
        d[p] = kernel::make_shell_pair_data(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, *arena[t]);
    });
  }
};

void run4(const Shells& O, double* out, double omega, const ExecOptions& opt) {
  const size_t n = O.nbf;
  require_out(out, n * n * n * n);
  if (n == 0) return;
  const std::vector<Pair> pairs = make_pairs(O, O, true);
  const size_t np = pairs.size();
  const PairTable tab(O, pairs, opt.nthreads);
  std::vector<size_t> row_start(np + 1);
  for (size_t p = 0; p < np; ++p) row_start[p + 1] = row_start[p] + (np - p);
  const size_t ntasks = row_start[np];
  const size_t n2 = n * n, n3 = n2 * n;
  parallel_tasks(ntasks, opt.nthreads, [&](size_t t, ThreadState& st) {
    const size_t p = static_cast<size_t>(std::upper_bound(row_start.begin(), row_start.end(), t) - row_start.begin()) - 1;
    const size_t q = p + (t - row_start[p]);
    const Pair bra = pairs[p], ket = pairs[q];
    const ShellView& sa = O.v[bra.i];
    const ShellView& sb = O.v[bra.j];
    const ShellView& sc = O.v[ket.i];
    const ShellView& sd = O.v[ket.j];
    const size_t di = O.dim[bra.i], dj = O.dim[bra.j], dk = O.dim[ket.i], dl = O.dim[ket.j];
    st.blk.resize(di * dj * dk * dl);
    kernel::coulomb_4c(tab.d[p], tab.d[q], omega, st.ws, st.blk.data());
    const bool ij = bra.i == bra.j, kl = ket.i == ket.j, pq = p == q;
    if (ij || kl || pq) canonicalise4(st, di, dj, dk, dl, ij, kl, pq);
    const double* b = st.blk.data();
    const size_t oa = sa.offset, ob = sb.offset, oc = sc.offset, od = sd.offset;
    for (size_t a = 0; a < di; ++a)
      for (size_t bb = 0; bb < dj; ++bb)
        for (size_t c = 0; c < dk; ++c)
          for (size_t d = 0; d < dl; ++d) {
            const double v = *b++;
            const size_t I = oa + a, J = ob + bb, K = oc + c, L = od + d;
            out[I * n3 + J * n2 + K * n + L] = v;
            out[J * n3 + I * n2 + K * n + L] = v;
            out[I * n3 + J * n2 + L * n + K] = v;
            out[J * n3 + I * n2 + L * n + K] = v;
            out[K * n3 + L * n2 + I * n + J] = v;
            out[L * n3 + K * n2 + I * n + J] = v;
            out[K * n3 + L * n2 + J * n + I] = v;
            out[L * n3 + K * n2 + J * n + I] = v;
          }
  });
}

size_t sq(size_t n) { return n * n; }

}  // namespace

// =================================================================================================
// public pointer API
// =================================================================================================

void overlap(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt,
       [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) { kernel::overlap(a, b, S.ang, ws, o); });
}

void overlap(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt) {
  const Shells A(bra), B(ket);
  run2(A, B, false, 1, out, opt,
       [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) { kernel::overlap(a, b, A.ang, ws, o); });
}

void kinetic(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt,
       [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) { kernel::kinetic(a, b, S.ang, ws, o); });
}

void nuclear(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2(S, S, true, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::nuclear(a, b, charges, S.ang, ws, o);
  });
}

void multipole(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
               const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::multipole: order must be in [0, 4]");
  const Shells S(basis);
  run2(S, S, true, kernel::multipole_ncomp(order), out, opt,
       [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
         kernel::multipole(a, b, origin.data(), order, S.ang, ws, o);
       });
}

void coulomb_2c(const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells S(aux);
  run2_coulomb(S, S, true, out, opt);
}

void coulomb_2c(const Basis& bra, const Basis& ket, double* out, const ExecOptions& opt) {
  const Shells A(bra), B(ket);
  run2_coulomb(A, B, false, out, opt);
}

void coulomb_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_coulomb(O, X, out, opt);
}

namespace {

// int a b c: overlap pair data of (a,b) built once per task and reused for all third shells of the
// task (kernel::make_overlap_pair_data). Tasks = (pair, chunk of auxiliary shells) as in
// run3_coulomb; every block comes from the same deterministic kernel call, so results do not depend
// on the thread count. The kernel is symmetric in (a, b) up to rounding; diagonal pairs copy their
// lower triangle so that the tensor is exactly symmetric in (mu, nu).
void run3_overlap(const Shells& O, const Shells& X, double* out, const ExecOptions& opt) {
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_out(out, n * n * m);
  if (n == 0 || m == 0) return;
  const std::vector<Pair> pairs = make_pairs(O, O, true);
  const std::vector<unsigned> korder = order_by_cost(X);
  const size_t nk = korder.size();
  int nt = opt.nthreads;
#if GTOINT_HAVE_OPENMP
  if (nt <= 0) nt = omp_get_max_threads();
#else
  nt = 1;
#endif
  if (nt < 1) nt = 1;
  size_t nchunk = 1;
  if (nt > 1) {
    const size_t want = 8 * static_cast<size_t>(nt);
    nchunk = (want + pairs.size() - 1) / pairs.size();
    nchunk = std::min(nchunk, std::max<size_t>(1, nk / 8));
  }
  const size_t chunk = (nk + nchunk - 1) / nchunk;
  nchunk = (nk + chunk - 1) / chunk;
  parallel_tasks(pairs.size() * nchunk, opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t / nchunk];
    const size_t c0 = (t % nchunk) * chunk, c1 = std::min(nk, c0 + chunk);
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j];
    const bool diag = pr.i == pr.j;
    Workspace::Scope scope(st.ws);
    const kernel::OverlapPairData pd = kernel::make_overlap_pair_data(sa, sb, O.ang, st.ws);
    for (size_t kk = c0; kk < c1; ++kk) {
      const unsigned k = korder[kk];
      const ShellView& sc = X.v[k];
      const size_t dk = X.dim[k];
      st.blk.resize(di * dj * dk);
      double* b = st.blk.data();
      kernel::overlap_3c(pd, sc, st.ws, b);
      if (diag)
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y)
            for (size_t z = 0; z < dk; ++z) b[(x * dj + y) * dk + z] = b[(y * dj + x) * dk + z];
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const double* src = b + (x * dj + y) * dk;
          double* d1 = out + ((sa.offset + x) * n + sb.offset + y) * m + sc.offset;
          for (size_t z = 0; z < dk; ++z) d1[z] = src[z];
          if (!diag) {
            double* d2 = out + ((sb.offset + y) * n + sa.offset + x) * m + sc.offset;
            for (size_t z = 0; z < dk; ++z) d2[z] = src[z];
          }
        }
    }
  });
}

}  // namespace

void overlap_3c(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_overlap(O, X, out, opt);
}

void coulomb_4c(const Basis& orb, double* out, const ExecOptions& opt) {
  const Shells O(orb);
  run4(O, out, opt.omega, opt);
}

// =================================================================================================
// vector-returning overloads
// =================================================================================================

std::vector<double> overlap(const Basis& basis, const ExecOptions& opt) {
  std::vector<double> r(sq(basis.nbf()));
  overlap(basis, r.data(), opt);
  return r;
}
std::vector<double> overlap(const Basis& bra, const Basis& ket, const ExecOptions& opt) {
  std::vector<double> r(bra.nbf() * ket.nbf());
  overlap(bra, ket, r.data(), opt);
  return r;
}
std::vector<double> kinetic(const Basis& basis, const ExecOptions& opt) {
  std::vector<double> r(sq(basis.nbf()));
  kinetic(basis, r.data(), opt);
  return r;
}
std::vector<double> nuclear(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt) {
  std::vector<double> r(sq(basis.nbf()));
  nuclear(basis, charges, r.data(), opt);
  return r;
}
std::vector<double> multipole(const Basis& basis, const std::array<double, 3>& origin, int order,
                              const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::multipole: order must be in [0, 4]");
  std::vector<double> r(static_cast<size_t>(kernel::multipole_ncomp(order)) * sq(basis.nbf()));
  multipole(basis, origin, order, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c(const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(sq(aux.nbf()));
  coulomb_2c(aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c(const Basis& bra, const Basis& ket, const ExecOptions& opt) {
  std::vector<double> r(bra.nbf() * ket.nbf());
  coulomb_2c(bra, ket, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(sq(orb.nbf()) * aux.nbf());
  coulomb_3c(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(sq(orb.nbf()) * aux.nbf());
  overlap_3c(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_4c(const Basis& orb, const ExecOptions& opt) {
  std::vector<double> r(sq(sq(orb.nbf())));
  coulomb_4c(orb, r.data(), opt);
  return r;
}

}  // namespace gtoint
