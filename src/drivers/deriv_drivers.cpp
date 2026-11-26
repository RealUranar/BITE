// Whole-tensor derivative drivers (ip1 form) and density-contracted gradient helpers
// (gtoint/derivatives.hpp). Parallelisation follows drivers.cpp: OpenMP `parallel` with num_threads from
// ExecOptions, dynamic task hand-out through an atomic counter, one Workspace per thread. Every output
// element (or per-task partial gradient) is produced by one deterministic kernel call sequence that does
// not depend on the scheduling; per-task partial gradients are summed in task order afterwards, so all
// results are bit-identical for every thread count.
#include "gtoint/derivatives.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "gtoint/config.hpp"
#include "integrals/deriv_kernels.hpp"
#include "math/cart2sph.hpp"

#if GTOINT_HAVE_OPENMP
#include <omp.h>
#endif

namespace gtoint {
namespace {

using kernel::Workspace;
using std::size_t;

constexpr unsigned kAB = kernel::kDerivA | kernel::kDerivB;
constexpr unsigned kABC = kAB | kernel::kDerivC;
constexpr unsigned kABCD = kABC | kernel::kDerivD;

// ---- shell tables / tasks ----------------------------------------------------------------------------

struct Shells {
  std::vector<ShellView> v;
  std::vector<size_t> dim;
  size_t nbf = 0;
  Angular ang;
  explicit Shells(const Basis& b) : ang(b.angular()) {
    v.reserve(b.nshell());
    for (size_t i = 0; i < b.nshell(); ++i) {
      v.push_back(b.shell(i));
      dim.push_back(static_cast<size_t>(kernel::block_dim(v.back(), ang)));
    }
    nbf = b.nbf();
  }
  size_t size() const { return v.size(); }
  double cost(size_t i) const {
    const ShellView& s = v[i];
    return static_cast<double>(s.nprim) * static_cast<double>(dim[i]) * static_cast<double>(2 * s.l + 3);
  }
};

void require_same_angular(const Shells& a, const Shells& b) {
  if (a.ang != b.ang)
    throw std::invalid_argument("gtoint: bases combined in one call must have the same Angular (cartesian/spherical)");
}
void require_out(const void* out, size_t n) {
  if (n != 0 && out == nullptr) throw std::invalid_argument("gtoint: output / input pointer is null");
}
void require_deriv_l(const Shells& s) {
  for (const ShellView& v : s.v)
    if (v.l > kernel::deriv_max_l)
      throw std::invalid_argument("gtoint: derivatives need shells with l <= " + std::to_string(kernel::deriv_max_l));
}

struct Pair {
  unsigned i, j;
  double cost;
};

// max over spherical components m of sum_c |C_l[m][c]| (1 for cartesian): |sph function| <= this * max |cart|
double cart2sph_rowsum(int l, Angular ang) {
  if (ang == Angular::Cartesian) return 1.0;
  const double* C = math::cart2sph_matrix(l);
  const int nc = ncart(l);
  double m = 0.0;
  for (int r = 0; r < nsph(l); ++r) {
    double s = 0.0;
    for (int c2 = 0; c2 < nc; ++c2) s += std::fabs(C[r * nc + c2]);
    m = std::max(m, s);
  }
  return m;
}

std::vector<Pair> make_pairs(const Shells& a) {
  std::vector<Pair> p;
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j <= i; ++j)
      p.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), a.cost(i) * a.cost(j) * (a.v[i].l + a.v[j].l + 2)});
  std::stable_sort(p.begin(), p.end(), [](const Pair& x, const Pair& y) { return x.cost > y.cost; });
  return p;
}

struct ThreadState {
  Workspace ws, pair_ws;
  std::vector<double> blk, w;
};

int team_size(int nthreads) {
  int nt = nthreads;
#if GTOINT_HAVE_OPENMP
  if (nt <= 0) nt = omp_get_max_threads();
#else
  nt = 1;
#endif
  return nt < 1 ? 1 : nt;
}

template <class F>
void parallel_tasks(size_t ntasks, int nthreads, F&& f) {
  if (ntasks == 0) return;
  int nt = team_size(nthreads);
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

// one-centre (auxiliary) data of every shell, built once in parallel (one arena per task chunk)
struct OneCentre {
  std::vector<std::unique_ptr<Workspace>> arena;
  std::vector<kernel::ShellPairData> d;
  void build(const Shells& S, int nthreads) {
    const size_t n = S.size();
    d.resize(n);
    const size_t nchunk = std::min<size_t>(n, 64);
    arena.resize(nchunk);
    for (auto& a : arena) a = std::make_unique<Workspace>();
    parallel_tasks(nchunk, nthreads, [&](size_t t, ThreadState&) {
      for (size_t k = t; k < n; k += nchunk) d[k] = kernel::make_one_centre_data(S.v[k], S.ang, *arena[t]);
    });
  }
};

// ---- two-index ip1 drivers -------------------------------------------------------------------------------

// fn(i, j, ws, blk) fills blk[2][3][ncomp][a][b] for shells i, j (centres A, B); operator symmetric in (a, b).
template <class Fn>
void run2_ip1(const Shells& S, int ncomp, double* out, const ExecOptions& opt, Fn&& fn) {
  const size_t n = S.nbf, nc = static_cast<size_t>(ncomp);
  require_out(out, 3 * nc * n * n);
  if (n == 0) return;
  require_deriv_l(S);
  const std::vector<Pair> pairs = make_pairs(S);
  parallel_tasks(pairs.size(), opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t];
    const ShellView& sa = S.v[pr.i];
    const ShellView& sb = S.v[pr.j];
    const size_t di = S.dim[pr.i], dj = S.dim[pr.j];
    const size_t blk = di * dj;
    st.blk.resize(2 * 3 * nc * blk);
    fn(pr.i, pr.j, st.ws, st.blk.data());
    const double* dA = st.blk.data();
    const double* dB = dA + 3 * nc * blk;
    const bool diag = pr.i == pr.j;
    for (size_t xc = 0; xc < 3 * nc; ++xc) {  // (x, comp) planes
      double* o = out + xc * n * n;
      const double* a = dA + xc * blk;
      const double* b = dB + xc * blk;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) o[(sa.offset + x) * n + sb.offset + y] = a[x * dj + y];
      if (!diag)
        for (size_t x = 0; x < di; ++x)
          for (size_t y = 0; y < dj; ++y) o[(sb.offset + y) * n + sa.offset + x] = b[x * dj + y];
    }
  });
}

// ---- three-index ip drivers --------------------------------------------------------------------------------

// kind 0: Coulomb, 1: three-centre overlap. which 0: d/d centre of mu (orbital), 1: d/d centre of P.
// Tasks (drivers/parallel.hpp planner, as the energy drivers): an orbital shell pair (i >= j) and a contiguous
// range of auxiliary shells of about equal cost; the pair data are built once per task, the blocks of the
// range are collected in a row buffer [centre][x][mu nu][P range] and written as contiguous runs.
void run3_ip(const Shells& O, const Shells& X, int kind, int which, double* out, const ExecOptions& opt) {
  require_same_angular(O, X);
  const size_t n = O.nbf, m = X.nbf;
  require_out(out, 3 * n * n * m);
  if (n == 0 || m == 0) return;
  if (which == 0)
    require_deriv_l(O);
  else
    require_deriv_l(X);
  const std::vector<Pair> pairs = make_pairs(O);
  // Coulomb: d/dA direct (derivative bra), d/dC by the Hermite shift, d/dB = -(A + C); aux derivative: plain pair
  const unsigned need = kind == 0 ? (which == 0 ? kernel::kPairNeedA : kernel::kPairNeedBase)
                                  : (which == 0 ? (kernel::kPairNeedA | kernel::kPairNeedB) : kernel::kPairNeedBase);
  OneCentre aux1;
  if (kind == 0) aux1.build(X, opt.nthreads);
  const unsigned mask = which == 0 ? kAB : kernel::kDerivC;
  const size_t ncen = which == 0 ? 2 : 1;
  const size_t n2m = n * n * m;
  auto offset_end = [&](size_t k) { return k < X.size() ? X.v[k].offset : m; };
  const std::vector<drv::Task> tasks = drv::plan_tasks(
      pairs.size(), opt.nthreads, [&](size_t) { return std::pair<size_t, size_t>(0, X.size()); },
      [&](size_t r, size_t k) { return pairs[r].cost * X.cost(k); });
  drv::parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const drv::Task tk = tasks[t];
    const Pair pr = pairs[tk.row];
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j], drow = di * dj;
    const bool diag = pr.i == pr.j;
    const size_t col0 = offset_end(tk.begin), ncols = offset_end(tk.end) - col0;
    st.buf.resize(ncen * 3 * drow * ncols);
    double* buf = st.buf.data();
    Workspace::Scope scope(st.ws);
    kernel::DerivPair cp{};
    kernel::DerivOverlapPair op{};
    if (kind == 0)
      cp = kernel::make_deriv_pair(sa, sb, O.ang, need, st.ws);
    else
      op = kernel::make_deriv_overlap_pair(sa, sb, O.ang, need, st.ws);
    for (size_t k = tk.begin; k < tk.end; ++k) {
      const size_t dk = X.dim[k], blk = drow * dk;
      st.blk.resize(ncen * 3 * blk);
      double* b = st.blk.data();
      if (kind == 0)
        kernel::coulomb_3c_deriv(cp, aux1.d[k], opt.omega, mask, st.ws, b);
      else
        kernel::overlap_3c_deriv(op, X.v[k], mask, st.ws, b);
      const size_t c0 = X.v[k].offset - col0;
      for (size_t cx = 0; cx < ncen * 3; ++cx)
        for (size_t row = 0; row < drow; ++row)
          std::memcpy(buf + (cx * drow + row) * ncols + c0, b + cx * blk + row * dk, dk * sizeof(double));
    }
    if (which == 1 && diag)  // aux derivative of a diagonal pair: exact symmetry in (mu, nu), lower triangle master
      for (size_t x = 0; x < 3; ++x)
        for (size_t p = 0; p < di; ++p)
          for (size_t q = p + 1; q < dj; ++q)
            std::memcpy(buf + (x * drow + p * dj + q) * ncols, buf + (x * drow + q * dj + p) * ncols, ncols * sizeof(double));
    const size_t bytes = ncols * sizeof(double);
    for (size_t x = 0; x < 3; ++x) {
      double* o = out + x * n2m;
      const double* g0 = buf + x * drow * ncols;                                    // A (orb) or C (aux)
      const double* g1 = which == 0 ? buf + (3 + x) * drow * ncols : g0;           // B (orb) or C (aux)
      for (size_t p = 0; p < di; ++p)
        for (size_t q = 0; q < dj; ++q) {
          std::memcpy(o + ((sa.offset + p) * n + sb.offset + q) * m + col0, g0 + (p * dj + q) * ncols, bytes);
          if (!diag) std::memcpy(o + ((sb.offset + q) * n + sa.offset + p) * m + col0, g1 + (p * dj + q) * ncols, bytes);
        }
    }
  });
}

// ---- four-index ip1 driver -------------------------------------------------------------------------------

struct DerivPairTable {
  std::vector<std::unique_ptr<Workspace>> arena;
  std::vector<kernel::DerivPair> d;
  DerivPairTable(const Shells& O, const std::vector<Pair>& pairs, int nthreads) : d(pairs.size()) {
    const size_t np = pairs.size();
    const size_t nchunk = std::min<size_t>(np, 64);
    arena.resize(nchunk);
    for (auto& a : arena) a = std::make_unique<Workspace>();
    // combined (dA, dB) view for the bra role and the dA view for the ket role: every quartet uses
    // (dAB|cd) and (ab|dC cd), d/dD by translational invariance
    const unsigned need = kernel::kPairNeedA | kernel::kPairNeedB;
    parallel_tasks(nchunk, nthreads, [&](size_t t, ThreadState&) {
      for (size_t p = t; p < np; p += nchunk)
        d[p] = kernel::make_deriv_pair(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, need, *arena[t]);
    });
  }
};

// out[(o0+u0) n^3 + (o1+u1) n^2 + (o2+u2) n + o3+u3] = blk[...], output slot s taking block axis perm[s];
// contiguous runs over the last output index (as the energy driver's scatter4).
void place4(double* out, size_t n, const double* blk, const size_t dim[4], const size_t off[4], const int perm[4]) {
  const size_t stride[4] = {dim[1] * dim[2] * dim[3], dim[2] * dim[3], dim[3], 1};
  const size_t x0 = static_cast<size_t>(perm[0]), x1 = static_cast<size_t>(perm[1]), x2 = static_cast<size_t>(perm[2]),
               x3 = static_cast<size_t>(perm[3]);
  const size_t n0 = dim[x0], n1 = dim[x1], n2 = dim[x2], n3 = dim[x3];
  const size_t s0 = stride[x0], s1 = stride[x1], s2 = stride[x2], s3 = stride[x3];
  for (size_t u0 = 0; u0 < n0; ++u0)
    for (size_t u1 = 0; u1 < n1; ++u1) {
      double* row01 = out + ((off[x0] + u0) * n + off[x1] + u1) * n * n;
      const double* src01 = blk + u0 * s0 + u1 * s1;
      for (size_t u2 = 0; u2 < n2; ++u2) {
        double* dst = row01 + (off[x2] + u2) * n + off[x3];
        const double* src = src01 + u2 * s2;
        for (size_t u3 = 0; u3 < n3; ++u3) dst[u3] = src[u3 * s3];
      }
    }
}

// Unique quartets (bra pair p >= ket pair q); one kernel call gives all four centre derivatives, each written to
// its two places of the ip1 tensor (first index = differentiated function). Places that coincide (equal shells)
// carry mathematically identical values and are written once.
void run4_ip1(const Shells& O, double* out, const ExecOptions& opt) {
  const size_t n = O.nbf;
  if (n > 40000) throw std::length_error("gtoint::coulomb_4c_deriv: 3 nbf^4 elements exceed the addressable size");
  require_out(out, 3 * n * n * n * n);
  if (n == 0) return;
  require_deriv_l(O);
  std::vector<Pair> pairs;  // natural order (neighbouring quartets write neighbouring places)
  for (unsigned i = 0; i < O.size(); ++i)
    for (unsigned j = 0; j <= i; ++j) pairs.push_back({i, j, O.cost(i) * O.cost(j) * (O.v[i].l + O.v[j].l + 2)});
  const size_t np = pairs.size();
  const DerivPairTable tab(O, pairs, opt.nthreads);
  const size_t n4 = n * n * n * n;
  const std::vector<drv::Task> tasks = drv::plan_tasks(
      np, opt.nthreads, [&](size_t p) { return std::pair<size_t, size_t>(0, p + 1); },
      [&](size_t p, size_t q) { return pairs[p].cost * pairs[q].cost; }, /*sort_by_cost=*/false);
  // places of each centre block: centre c -> output slot order
  static constexpr int perms[8][4] = {{0, 1, 2, 3}, {0, 1, 3, 2}, {1, 0, 2, 3}, {1, 0, 3, 2},
                                      {2, 3, 0, 1}, {2, 3, 1, 0}, {3, 2, 0, 1}, {3, 2, 1, 0}};
  drv::parallel_tasks(tasks.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const drv::Task tk = tasks[t];
    const size_t p = tk.row;
    for (size_t q = tk.begin; q < tk.end; ++q) {
      const Pair bra = pairs[p], ket = pairs[q];
      const size_t dim[4] = {O.dim[bra.i], O.dim[bra.j], O.dim[ket.i], O.dim[ket.j]};
      const size_t off[4] = {O.v[bra.i].offset, O.v[bra.j].offset, O.v[ket.i].offset, O.v[ket.j].offset};
      const size_t blk = dim[0] * dim[1] * dim[2] * dim[3];
      st.blk.resize(12 * blk);
      kernel::coulomb_4c_deriv(tab.d[p], tab.d[q], opt.omega, kABCD, st.ws, st.blk.data());
      size_t sig[8][4];
      for (int pl = 0; pl < 8; ++pl) {
        for (int s = 0; s < 4; ++s) sig[pl][s] = off[perms[pl][s]];
        bool dup = false;
        for (int r = 0; r < pl && !dup; ++r)
          dup = sig[r][0] == sig[pl][0] && sig[r][1] == sig[pl][1] && sig[r][2] == sig[pl][2] && sig[r][3] == sig[pl][3];
        if (dup) continue;
        const int cen = perms[pl][0];
        for (size_t x = 0; x < 3; ++x)
          place4(out + x * n4, n, st.blk.data() + (static_cast<size_t>(cen) * 3 + x) * blk, dim, off, perms[pl]);
      }
    }
  });
}

// ---- gradient helpers -------------------------------------------------------------------------------------

void check_atoms(const Shells& S, int natom, const char* what) {
  if (natom < 0) throw std::invalid_argument("gtoint: natom must be >= 0");
  for (size_t i = 0; i < S.size(); ++i) {
    const int a = S.v[i].atom;
    if (a < 0)
      throw std::invalid_argument(std::string("gtoint: ") + what + " gradient: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (a >= natom)
      throw std::invalid_argument(std::string("gtoint: ") + what + " gradient: shell " + std::to_string(i) +
                                  " atom index " + std::to_string(a) + " >= natom");
  }
}

int natom_of(const Shells& S) {
  int m = -1;
  for (const ShellView& v : S.v) {
    if (v.atom < 0) throw std::invalid_argument("gtoint: gradient helpers need Shell::atom >= 0 on every shell");
    m = std::max(m, v.atom);
  }
  return m + 1;
}

// Row tasks: task r = shell r of S with all partners j <= r; each task accumulates into its own [natom][3]
// slot, slots are summed in task order (deterministic).
template <class F>
void run_rows(size_t nrows, int natom, double* out, const ExecOptions& opt, F&& f) {
  const size_t g = 3 * static_cast<size_t>(natom);
  std::fill(out, out + g, 0.0);
  if (nrows == 0 || g == 0) return;
  std::vector<double> part(nrows * g, 0.0);
  parallel_tasks(nrows, opt.nthreads, [&](size_t t, ThreadState& st) {
    const size_t r = nrows - 1 - t;  // largest rows first
    f(r, st, part.data() + r * g);
  });
  for (size_t r = 0; r < nrows; ++r)
    for (size_t e = 0; e < g; ++e) out[e] += part[r * g + e];
}

// sum_{x in block} w[x] * g[x] for a [di][dj] block with weights from a full n x n matrix M:
// w = M[mu][nu] + M[nu][mu] (off-diagonal shell pair) or M[mu][nu] (diagonal pair)
double contract2(const double* g, const double* M, size_t n, size_t oa, size_t di, size_t ob, size_t dj, bool diag) {
  double s = 0.0;
  for (size_t x = 0; x < di; ++x)
    for (size_t y = 0; y < dj; ++y) {
      const size_t mu = oa + x, nu = ob + y;
      const double w = diag ? M[mu * n + nu] : M[mu * n + nu] + M[nu * n + mu];
      s += w * g[x * dj + y];
    }
  return s;
}

// two-index gradient: fn(a, b, ws, blk) fills blk[ncen][3][a][b] where centres 0, 1 are A, B and centres
// 2.. (if any) are handled by extra(cen, ...) -> atom index (-1 drop)
template <class Fn, class Extra>
void grad2(const Shells& S, const double* M, int natom, double* out, const ExecOptions& opt, size_t ncen, Fn&& fn,
           Extra&& extra_atom) {
  const size_t n = S.nbf;
  require_out(M, n * n);
  require_out(out, 3 * static_cast<size_t>(natom));
  require_deriv_l(S);
  run_rows(S.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    const ShellView& sa = S.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = S.v[j];
      const size_t di = S.dim[i], dj = S.dim[j], blk = di * dj;
      st.blk.resize(ncen * 3 * blk);
      fn(sa, sb, st.ws, st.blk.data());
      const bool diag = i == j;
      for (size_t c = 0; c < ncen; ++c) {
        const int atom = c == 0 ? sa.atom : c == 1 ? sb.atom : extra_atom(c - 2);
        if (atom < 0) continue;
        for (size_t x = 0; x < 3; ++x)
          g[3 * static_cast<size_t>(atom) + x] +=
              contract2(st.blk.data() + (c * 3 + x) * blk, M, n, sa.offset, di, sb.offset, dj, diag);
      }
    }
  });
}

// Density-contracted nuclear attraction gradient of shell pair (i >= j): gab[0|1] += A / B pieces,
// gq[3k + x] += charge-position pieces (Hermite method, kernel::nuclear_deriv_contracted).
void nuclear_pair_contracted(const Shells& S, size_t i, size_t j, const double* D, std::span<const PointCharge> charges,
                             ThreadState& st, double gab[2][3], double* gq) {
  const ShellView& sa = S.v[i];
  const ShellView& sb = S.v[j];
  const size_t n = S.nbf, di = S.dim[i], dj = S.dim[j];
  const bool diag = i == j;
  std::vector<double>& w = st.w;
  w.resize(di * dj);
  double wmax = 0.0;
  for (size_t x = 0; x < di; ++x)
    for (size_t y = 0; y < dj; ++y) {
      const size_t mu = sa.offset + x, nu = sb.offset + y;
      w[x * dj + y] = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
      wmax = std::max(wmax, std::fabs(w[x * dj + y]));
    }
  if (wmax == 0.0) return;
  Workspace::Scope scope(st.pair_ws);
  const kernel::DerivPair pd = kernel::make_deriv_pair(sa, sb, S.ang, kernel::kPairNeedA, st.pair_ws);
  const kernel::ContractedBra cb = kernel::contract_deriv_bra(pd, w.data(), st.pair_ws);
  kernel::nuclear_deriv_contracted(cb, charges, st.ws, gab, gq);
}

}  // namespace

// =================================================================================================
// drivers
// =================================================================================================

void overlap_deriv(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::overlap_deriv(S.v[i], S.v[j], S.ang, ws, o);
  });
}

void kinetic_deriv(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::kinetic_deriv(S.v[i], S.v[j], S.ang, ws, o);
  });
}

void nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::nuclear_deriv(S.v[i], S.v[j], charges, S.ang, ws, o);
  });
}

void multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
                     const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::multipole_deriv: order must be in [0, 4]");
  const Shells S(basis);
  run2_ip1(S, kernel::multipole_ncomp(order), out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::multipole_deriv(S.v[i], S.v[j], origin.data(), order, S.ang, ws, o);
  });
}

void coulomb_2c_deriv(const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells S(aux);
  require_deriv_l(S);
  OneCentre one;
  one.build(S, opt.nthreads);
  run2_ip1(S, 1, out, opt, [&](size_t i, size_t j, Workspace& ws, double* o) {
    kernel::coulomb_2c_deriv(one.d[i], one.d[j], opt.omega, ws, o);
  });
}

void nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges, const double* D, double* out,
                          const ExecOptions& opt) {
  const Shells S(basis);
  const size_t nq = charges.size(), n = S.nbf;
  require_out(out, 3 * nq);
  require_out(D, n * n);
  require_deriv_l(S);
  const int nslots = static_cast<int>(nq);
  run_rows(S.size(), nslots, out, opt, [&](size_t i, ThreadState& st, double* g) {
    for (size_t j = 0; j <= i; ++j) {
      double gab[2][3] = {{0, 0, 0}, {0, 0, 0}};
      nuclear_pair_contracted(S, i, j, D, charges, st, gab, g);
    }
  });
}

void coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_ip(O, X, 0, 0, out, opt);
}
void coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_ip(O, X, 0, 1, out, opt);
}
void overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_ip(O, X, 1, 0, out, opt);
}
void overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  run3_ip(O, X, 1, 1, out, opt);
}

void coulomb_4c_deriv(const Basis& orb, double* out, const ExecOptions& opt) {
  const Shells O(orb);
  run4_ip1(O, out, opt);
}

// ---- vector overloads -------------------------------------------------------------------------------------

std::vector<double> overlap_deriv(const Basis& basis, const ExecOptions& opt) {
  std::vector<double> r(3 * basis.nbf() * basis.nbf());
  overlap_deriv(basis, r.data(), opt);
  return r;
}
std::vector<double> kinetic_deriv(const Basis& basis, const ExecOptions& opt) {
  std::vector<double> r(3 * basis.nbf() * basis.nbf());
  kinetic_deriv(basis, r.data(), opt);
  return r;
}
std::vector<double> nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt) {
  std::vector<double> r(3 * basis.nbf() * basis.nbf());
  nuclear_deriv(basis, charges, r.data(), opt);
  return r;
}
std::vector<double> multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order,
                                    const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::multipole_deriv: order must be in [0, 4]");
  std::vector<double> r(3 * static_cast<size_t>(kernel::multipole_ncomp(order)) * basis.nbf() * basis.nbf());
  multipole_deriv(basis, origin, order, r.data(), opt);
  return r;
}
std::vector<double> nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges,
                                         std::span<const double> D, const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf()) throw std::invalid_argument("gtoint::nuclear_charge_deriv: D must be nbf x nbf");
  std::vector<double> r(3 * charges.size());
  nuclear_charge_deriv(basis, charges, D.data(), r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c_deriv(const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(3 * aux.nbf() * aux.nbf());
  coulomb_2c_deriv(aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(3 * orb.nbf() * orb.nbf() * aux.nbf());
  coulomb_3c_deriv_orb(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(3 * orb.nbf() * orb.nbf() * aux.nbf());
  coulomb_3c_deriv_aux(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(3 * orb.nbf() * orb.nbf() * aux.nbf());
  overlap_3c_deriv_orb(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt) {
  std::vector<double> r(3 * orb.nbf() * orb.nbf() * aux.nbf());
  overlap_3c_deriv_aux(orb, aux, r.data(), opt);
  return r;
}
std::vector<double> coulomb_4c_deriv(const Basis& orb, const ExecOptions& opt) {
  const size_t n = orb.nbf();
  if (n > 40000) throw std::length_error("gtoint::coulomb_4c_deriv: 3 nbf^4 elements exceed the addressable size");
  std::vector<double> r(3 * n * n * n * n);
  coulomb_4c_deriv(orb, r.data(), opt);
  return r;
}

// =================================================================================================
// gradient helpers
// =================================================================================================

void overlap_gradient(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  check_atoms(S, natom, "overlap");
  grad2(S, W, natom, out, opt, 2,
        [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) { kernel::overlap_deriv(a, b, S.ang, ws, o); },
        [](size_t) { return -1; });
}

void kinetic_gradient(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  check_atoms(S, natom, "kinetic");
  grad2(S, D, natom, out, opt, 2,
        [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) { kernel::kinetic_deriv(a, b, S.ang, ws, o); },
        [](size_t) { return -1; });
}

void nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                      std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  check_atoms(S, natom, "nuclear");
  const size_t nq = charges.size();
  if (!charge_atom.empty() && charge_atom.size() != nq)
    throw std::invalid_argument("gtoint::nuclear_gradient: charge_atom must be empty or have one entry per charge");
  std::vector<int> qa(nq);
  for (size_t k = 0; k < nq; ++k) {
    qa[k] = charge_atom.empty() ? static_cast<int>(k) : charge_atom[k];
    if (qa[k] < -1 || qa[k] >= natom)
      throw std::invalid_argument("gtoint::nuclear_gradient: charge atom index of charge " + std::to_string(k) +
                                  " outside [-1, natom)");
  }
  require_out(D, S.nbf * S.nbf);
  require_out(out, 3 * static_cast<size_t>(natom));
  require_deriv_l(S);
  run_rows(S.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    std::vector<double>& gq = st.blk;  // per-charge pieces of one row
    gq.assign(3 * nq, 0.0);
    double gab_row[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (size_t j = 0; j <= i; ++j) {
      double gab[2][3] = {{0, 0, 0}, {0, 0, 0}};
      nuclear_pair_contracted(S, i, j, D, charges, st, gab, gq.data());
      for (size_t x = 0; x < 3; ++x) {
        gab_row[0][x] += gab[0][x];
        g[3 * static_cast<size_t>(S.v[j].atom) + x] += gab[1][x];
      }
    }
    for (size_t x = 0; x < 3; ++x) g[3 * static_cast<size_t>(S.v[i].atom) + x] += gab_row[0][x];
    for (size_t k = 0; k < nq; ++k)
      if (qa[k] >= 0)
        for (size_t x = 0; x < 3; ++x) g[3 * static_cast<size_t>(qa[k]) + x] += gq[3 * k + x];
  });
}

void coulomb_3c_gradient(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                         double* out, const ExecOptions& opt) {
  const Shells O(orb), X(aux);
  require_same_angular(O, X);
  check_atoms(O, natom, "coulomb_3c");
  check_atoms(X, natom, "coulomb_3c");
  const size_t n = O.nbf, m = X.nbf;
  require_out(D, n * n);
  require_out(c, m);
  require_out(out, 3 * static_cast<size_t>(natom));
  require_deriv_l(O);
  require_deriv_l(X);
  // one-centre data of the auxiliary shells, built once
  OneCentre aux1;
  aux1.build(X, opt.nthreads);
  // Screening (Schwarz x density, per (pair, aux shell) contribution, threshold of opt.screening):
  //   |g pieces| <= 2 (Qd_ab Q_P + Q_ab Qd_P) sum_r |w_r| sum_f |c_f|
  // Q_P: exact (P|P) Schwarz factor; Qd_P: same for d/dC (cartesian c+ / c- shells, times the cart->sph row
  // sums); Q_ab, Qd_ab: rigorous Gaussian-envelope bounds of the pair and of its d/dA (drivers/screening.hpp).
  const double tau = (opt.screening.enabled && opt.screening.threshold > 0.0 && std::isfinite(opt.screening.threshold))
                         ? opt.screening.threshold
                         : 0.0;
  std::vector<double> qp, qdp, csum;
  std::vector<drv::Envelope> envO;
  if (tau > 0.0) {
    qp.resize(X.size());
    qdp.resize(X.size());
    csum.resize(X.size());
    envO.resize(O.size());
    for (size_t i = 0; i < O.size(); ++i) envO[i] = drv::shell_envelope(O.v[i], O.ang);
    parallel_tasks(X.size(), opt.nthreads, [&](size_t k, ThreadState& st) {
      Workspace::Scope sc(st.ws);
      qp[k] = drv::schwarz_aux(aux1.d[k], opt.omega, st.ws);
      const kernel::DerivShell ds = kernel::make_deriv_shell(X.v[k], st.ws);
      double q = drv::schwarz_aux(kernel::make_one_centre_data(ds.plus, Angular::Cartesian, st.ws), opt.omega, st.ws);
      if (ds.has_minus)
        q += X.v[k].l *
             drv::schwarz_aux(kernel::make_one_centre_data(ds.minus, Angular::Cartesian, st.ws), opt.omega, st.ws);
      qdp[k] = cart2sph_rowsum(X.v[k].l, X.ang) * q;
      double cs = 0.0;
      for (size_t f = 0; f < X.dim[k]; ++f) cs += std::fabs(c[X.v[k].offset + f]);
      csum[k] = cs;
    });
  }
  run_rows(O.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    const ShellView& sa = O.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = O.v[j];
      const size_t di = O.dim[i], dj = O.dim[j];
      const bool diag = i == j;
      Workspace::Scope scope(st.pair_ws);
      double qab = 0.0, qdab = 0.0;
      if (tau > 0.0) {
        qab = drv::schwarz_envelope(drv::pair_envelope(envO[i], envO[j]));
        const kernel::DerivShell ds = kernel::make_deriv_shell(sa, st.pair_ws);
        double q = drv::schwarz_envelope(drv::pair_envelope(drv::shell_envelope(ds.plus, Angular::Cartesian), envO[j]));
        if (ds.has_minus)
          q += sa.l * drv::schwarz_envelope(drv::pair_envelope(drv::shell_envelope(ds.minus, Angular::Cartesian), envO[j]));
        qdab = cart2sph_rowsum(sa.l, O.ang) * q;
      }
      const kernel::DerivPair pd = kernel::make_deriv_pair(sa, sb, O.ang, kernel::kPairNeedA, st.pair_ws);
      // symmetrised density weights of the pair block
      std::vector<double>& w = st.w;
      const size_t nw = di * dj;
      w.resize(nw);
      double wmax = 0.0;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = sa.offset + x, nu = sb.offset + y;
          w[x * dj + y] = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
          wmax = std::max(wmax, std::fabs(w[x * dj + y]));
        }
      if (wmax == 0.0) continue;
      double wsum = 0.0;
      for (double x : w) wsum += std::fabs(x);
      // density-contracted derivative bra (once per pair), then one contracted kernel call per aux shell
      const kernel::ContractedBra cb = kernel::contract_deriv_bra(pd, w.data(), st.pair_ws);
      for (size_t k = 0; k < X.size(); ++k) {
        const ShellView& sc = X.v[k];
        if (tau > 0.0 && 2.0 * (qdab * qp[k] + qab * qdp[k]) * wsum * csum[k] < tau) continue;
        double gk[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        kernel::coulomb_3c_deriv_contracted(cb, aux1.d[k], c + sc.offset, opt.omega, st.ws, gk);
        const int atoms[3] = {sa.atom, sb.atom, sc.atom};
        for (size_t cen = 0; cen < 3; ++cen)
          for (size_t x = 0; x < 3; ++x) g[3 * static_cast<size_t>(atoms[cen]) + x] += gk[cen][x];
      }
    }
  });
}

void coulomb_2c_gradient(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                         const ExecOptions& opt) {
  const Shells S(aux);
  check_atoms(S, natom, "coulomb_2c");
  const size_t m = S.nbf;
  require_out(c, m);
  require_out(c2, m);
  require_out(out, 3 * static_cast<size_t>(natom));
  require_deriv_l(S);
  OneCentre one;
  one.build(S, opt.nthreads);
  run_rows(S.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    const ShellView& sa = S.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = S.v[j];
      const size_t di = S.dim[i], dj = S.dim[j], blk = di * dj;
      st.blk.resize(6 * blk);
      kernel::coulomb_2c_deriv(one.d[i], one.d[j], opt.omega, st.ws, st.blk.data());
      const bool diag = i == j;
      const int atoms[2] = {sa.atom, sb.atom};
      for (size_t cen = 0; cen < 2; ++cen)
        for (size_t x = 0; x < 3; ++x) {
          const double* gb = st.blk.data() + (cen * 3 + x) * blk;
          double s = 0.0;
          for (size_t p = 0; p < di; ++p)
            for (size_t q = 0; q < dj; ++q) {
              const size_t P = sa.offset + p, Q = sb.offset + q;
              const double w = diag ? c[P] * c2[Q] : c[P] * c2[Q] + c[Q] * c2[P];
              s += w * gb[p * dj + q];
            }
          g[3 * static_cast<size_t>(atoms[cen]) + x] += s;
        }
    }
  });
}

// ---- vector overloads ---------------------------------------------------------------------------------------

namespace {
void require_size(std::span<const double> v, size_t n, const char* what) {
  if (v.size() != n) throw std::invalid_argument(std::string("gtoint: ") + what + " has the wrong size");
}
}  // namespace

std::vector<double> overlap_gradient(const Basis& basis, std::span<const double> W, const ExecOptions& opt) {
  require_size(W, basis.nbf() * basis.nbf(), "overlap_gradient: W");
  const int na = natom_of(Shells(basis));
  std::vector<double> r(3 * static_cast<size_t>(na));
  overlap_gradient(basis, W.data(), na, r.data(), opt);
  return r;
}
std::vector<double> kinetic_gradient(const Basis& basis, std::span<const double> D, const ExecOptions& opt) {
  require_size(D, basis.nbf() * basis.nbf(), "kinetic_gradient: D");
  const int na = natom_of(Shells(basis));
  std::vector<double> r(3 * static_cast<size_t>(na));
  kinetic_gradient(basis, D.data(), na, r.data(), opt);
  return r;
}
std::vector<double> nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges,
                                     std::span<const double> D, std::span<const int> charge_atom,
                                     const ExecOptions& opt) {
  require_size(D, basis.nbf() * basis.nbf(), "nuclear_gradient: D");
  int na = natom_of(Shells(basis));
  if (charge_atom.empty())
    na = std::max(na, static_cast<int>(charges.size()));
  else
    for (int a : charge_atom) na = std::max(na, a + 1);
  std::vector<double> r(3 * static_cast<size_t>(na));
  nuclear_gradient(basis, charges, D.data(), charge_atom, na, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_gradient(const Basis& orb, const Basis& aux, std::span<const double> D,
                                        std::span<const double> c, const ExecOptions& opt) {
  require_size(D, orb.nbf() * orb.nbf(), "coulomb_3c_gradient: D");
  require_size(c, aux.nbf(), "coulomb_3c_gradient: c");
  const int na = std::max(natom_of(Shells(orb)), natom_of(Shells(aux)));
  std::vector<double> r(3 * static_cast<size_t>(na));
  coulomb_3c_gradient(orb, aux, D.data(), c.data(), na, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c_gradient(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                        const ExecOptions& opt) {
  require_size(c, aux.nbf(), "coulomb_2c_gradient: c");
  require_size(c2, aux.nbf(), "coulomb_2c_gradient: c2");
  const int na = natom_of(Shells(aux));
  std::vector<double> r(3 * static_cast<size_t>(na));
  coulomb_2c_gradient(aux, c.data(), c2.data(), na, r.data(), opt);
  return r;
}

}  // namespace gtoint
