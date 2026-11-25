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
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtoint/config.hpp"
#include "integrals/deriv_kernels.hpp"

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

std::vector<Pair> make_pairs(const Shells& a) {
  std::vector<Pair> p;
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j <= i; ++j)
      p.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), a.cost(i) * a.cost(j) * (a.v[i].l + a.v[j].l + 2)});
  std::stable_sort(p.begin(), p.end(), [](const Pair& x, const Pair& y) { return x.cost > y.cost; });
  return p;
}

std::vector<unsigned> order_by_cost(const Shells& s) {
  std::vector<unsigned> o(s.size());
  for (size_t i = 0; i < o.size(); ++i) o[i] = static_cast<unsigned>(i);
  std::stable_sort(o.begin(), o.end(), [&](unsigned x, unsigned y) { return s.cost(x) > s.cost(y); });
  return o;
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

// chunking of the auxiliary loop of a pair task (load balance only; results independent of it)
size_t aux_chunks(size_t npairs, size_t nk, int nthreads) {
  const int nt = team_size(nthreads);
  size_t nchunk = 1;
  if (nt > 1 && npairs > 0) {
    const size_t want = 8 * static_cast<size_t>(nt);
    nchunk = (want + npairs - 1) / npairs;
    nchunk = std::min(nchunk, std::max<size_t>(1, nk / 8));
  }
  return std::max<size_t>(nchunk, 1);
}

// ---- two-index ip1 drivers -------------------------------------------------------------------------------

// fn(a, b, ws, blk) fills blk[2][3][ncomp][a][b] (centres A, B); operator symmetric in (a, b).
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
    fn(sa, sb, st.ws, st.blk.data());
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
  const std::vector<unsigned> korder = order_by_cost(X);
  const size_t nk = korder.size();
  size_t nchunk = aux_chunks(pairs.size(), nk, opt.nthreads);
  const size_t chunk = (nk + nchunk - 1) / nchunk;
  nchunk = (nk + chunk - 1) / chunk;
  const unsigned need = which == 0 ? (kernel::kPairNeedA | kernel::kPairNeedB) : kernel::kPairNeedBase;
  const unsigned mask = which == 0 ? kAB : kernel::kDerivC;
  const size_t ncen = which == 0 ? 2 : 1;
  const size_t n2m = n * n * m;
  parallel_tasks(pairs.size() * nchunk, opt.nthreads, [&](size_t t, ThreadState& st) {
    const Pair pr = pairs[t / nchunk];
    const size_t c0 = (t % nchunk) * chunk, c1 = std::min(nk, c0 + chunk);
    const ShellView& sa = O.v[pr.i];
    const ShellView& sb = O.v[pr.j];
    const size_t di = O.dim[pr.i], dj = O.dim[pr.j];
    const bool diag = pr.i == pr.j;
    Workspace::Scope scope(st.pair_ws);
    kernel::DerivPair cp{};
    kernel::DerivOverlapPair op{};
    if (kind == 0)
      cp = kernel::make_deriv_pair(sa, sb, O.ang, need, st.pair_ws);
    else
      op = kernel::make_deriv_overlap_pair(sa, sb, O.ang, need, st.pair_ws);
    for (size_t kk = c0; kk < c1; ++kk) {
      const unsigned k = korder[kk];
      const ShellView& sc = X.v[k];
      const size_t dk = X.dim[k];
      const size_t blk = di * dj * dk;
      st.blk.resize(ncen * 3 * blk);
      double* b = st.blk.data();
      if (kind == 0)
        kernel::coulomb_3c_deriv(cp, sc, opt.omega, mask, st.ws, b);
      else
        kernel::overlap_3c_deriv(op, sc, mask, st.ws, b);
      for (size_t x = 0; x < 3; ++x) {
        const double* g0 = b + x * blk;                                    // A (orb) or C (aux)
        const double* g1 = which == 0 ? b + 3 * blk + x * blk : nullptr;   // B (orb)
        double* o = out + x * n2m;
        for (size_t p = 0; p < di; ++p)
          for (size_t q = 0; q < dj; ++q) {
            const double* src0 = g0 + (p * dj + q) * dk;
            // aux derivative of a diagonal pair: lower triangle is the master (exact symmetry in mu, nu)
            const double* srcs = (which == 1 && diag && q > p) ? g0 + (q * dj + p) * dk : src0;
            double* d1 = o + ((sa.offset + p) * n + sb.offset + q) * m + sc.offset;
            for (size_t z = 0; z < dk; ++z) d1[z] = srcs[z];
            if (!diag) {
              const double* src1 = which == 0 ? g1 + (p * dj + q) * dk : src0;
              double* d2 = o + ((sb.offset + q) * n + sa.offset + p) * m + sc.offset;
              for (size_t z = 0; z < dk; ++z) d2[z] = src1[z];
            }
          }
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
    parallel_tasks(nchunk, nthreads, [&](size_t t, ThreadState&) {
      for (size_t p = t; p < np; p += nchunk)
        d[p] = kernel::make_deriv_pair(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, kernel::kPairNeedAll, *arena[t]);
    });
  }
};

void run4_ip1(const Shells& O, double* out, const ExecOptions& opt) {
  const size_t n = O.nbf;
  require_out(out, 3 * n * n * n * n);
  if (n == 0) return;
  require_deriv_l(O);
  const std::vector<Pair> pairs = make_pairs(O);
  const size_t np = pairs.size();
  const DerivPairTable tab(O, pairs, opt.nthreads);
  std::vector<size_t> row_start(np + 1);
  for (size_t p = 0; p < np; ++p) row_start[p + 1] = row_start[p] + (np - p);
  const size_t ntasks = row_start[np];
  const size_t n2 = n * n, n3 = n2 * n, n4 = n3 * n;
  parallel_tasks(ntasks, opt.nthreads, [&](size_t t, ThreadState& st) {
    const size_t p =
        static_cast<size_t>(std::upper_bound(row_start.begin(), row_start.end(), t) - row_start.begin()) - 1;
    const size_t q = p + (t - row_start[p]);
    const Pair bra = pairs[p], ket = pairs[q];
    const ShellView& sa = O.v[bra.i];
    const ShellView& sb = O.v[bra.j];
    const ShellView& sc = O.v[ket.i];
    const ShellView& sd = O.v[ket.j];
    const size_t di = O.dim[bra.i], dj = O.dim[bra.j], dk = O.dim[ket.i], dl = O.dim[ket.j];
    const size_t blk = di * dj * dk * dl;
    st.blk.resize(12 * blk);
    kernel::coulomb_4c_deriv(tab.d[p], tab.d[q], opt.omega, kABCD, st.ws, st.blk.data());
    const size_t oa = sa.offset, ob = sb.offset, oc = sc.offset, od = sd.offset;
    for (size_t x = 0; x < 3; ++x) {
      const double* GA = st.blk.data() + (0 * 3 + x) * blk;
      const double* GB = st.blk.data() + (1 * 3 + x) * blk;
      const double* GC = st.blk.data() + (2 * 3 + x) * blk;
      const double* GD = st.blk.data() + (3 * 3 + x) * blk;
      double* o = out + x * n4;
      size_t e = 0;
      for (size_t a = 0; a < di; ++a)
        for (size_t b = 0; b < dj; ++b)
          for (size_t c = 0; c < dk; ++c)
            for (size_t d = 0; d < dl; ++d, ++e) {
              const size_t I = oa + a, J = ob + b, K = oc + c, L = od + d;
              o[I * n3 + J * n2 + K * n + L] = GA[e];
              o[I * n3 + J * n2 + L * n + K] = GA[e];
              o[J * n3 + I * n2 + K * n + L] = GB[e];
              o[J * n3 + I * n2 + L * n + K] = GB[e];
              o[K * n3 + L * n2 + I * n + J] = GC[e];
              o[K * n3 + L * n2 + J * n + I] = GC[e];
              o[L * n3 + K * n2 + I * n + J] = GD[e];
              o[L * n3 + K * n2 + J * n + I] = GD[e];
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

}  // namespace

// =================================================================================================
// drivers
// =================================================================================================

void overlap_deriv(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::overlap_deriv(a, b, S.ang, ws, o);
  });
}

void kinetic_deriv(const Basis& basis, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::kinetic_deriv(a, b, S.ang, ws, o);
  });
}

void nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  run2_ip1(S, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::nuclear_deriv(a, b, charges, S.ang, ws, o);
  });
}

void multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
                     const ExecOptions& opt) {
  if (order < 0 || order > 4) throw std::invalid_argument("gtoint::multipole_deriv: order must be in [0, 4]");
  const Shells S(basis);
  run2_ip1(S, kernel::multipole_ncomp(order), out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::multipole_deriv(a, b, origin.data(), order, S.ang, ws, o);
  });
}

void coulomb_2c_deriv(const Basis& aux, double* out, const ExecOptions& opt) {
  const Shells S(aux);
  run2_ip1(S, 1, out, opt, [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
    kernel::coulomb_2c_deriv(a, b, opt.omega, S.ang, ws, o);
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
    const ShellView& sa = S.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = S.v[j];
      const size_t di = S.dim[i], dj = S.dim[j], blk = di * dj;
      st.blk.resize((2 + nq) * 3 * blk);
      kernel::nuclear_deriv_all(sa, sb, charges, S.ang, st.ws, st.blk.data());
      for (size_t k = 0; k < nq; ++k)
        for (size_t x = 0; x < 3; ++x)
          g[3 * k + x] += contract2(st.blk.data() + ((2 + k) * 3 + x) * blk, D, n, sa.offset, di, sb.offset, dj, i == j);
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
  grad2(S, D, natom, out, opt, 2 + nq,
        [&](const ShellView& a, const ShellView& b, Workspace& ws, double* o) {
          kernel::nuclear_deriv_all(a, b, charges, S.ang, ws, o);
        },
        [&](size_t k) { return qa[k]; });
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
  run_rows(O.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    const ShellView& sa = O.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = O.v[j];
      const size_t di = O.dim[i], dj = O.dim[j];
      const bool diag = i == j;
      Workspace::Scope scope(st.pair_ws);
      const kernel::DerivPair pd = kernel::make_deriv_pair(sa, sb, O.ang, kernel::kPairNeedAll, st.pair_ws);
      // symmetrised density weights of the pair block
      std::vector<double>& w = st.w;
      const size_t nw = di * dj;
      w.resize(nw);
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = sa.offset + x, nu = sb.offset + y;
          w[x * dj + y] = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
        }
      for (size_t k = 0; k < X.size(); ++k) {
        const ShellView& sc = X.v[k];
        const size_t dk = X.dim[k], blk = di * dj * dk;
        st.blk.resize(9 * blk);
        double* b = st.blk.data();
        kernel::coulomb_3c_deriv(pd, sc, opt.omega, kABC, st.ws, b);
        const int atoms[3] = {sa.atom, sb.atom, sc.atom};
        for (size_t cen = 0; cen < 3; ++cen)
          for (size_t x = 0; x < 3; ++x) {
            const double* gb = b + (cen * 3 + x) * blk;
            double s = 0.0;
            for (size_t pq = 0; pq < nw; ++pq) {
              const double* row = gb + pq * dk;
              double t = 0.0;
              for (size_t z = 0; z < dk; ++z) t += row[z] * c[sc.offset + z];
              s += w[pq] * t;
            }
            g[3 * static_cast<size_t>(atoms[cen]) + x] += s;
          }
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
  run_rows(S.size(), natom, out, opt, [&](size_t i, ThreadState& st, double* g) {
    const ShellView& sa = S.v[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = S.v[j];
      const size_t di = S.dim[i], dj = S.dim[j], blk = di * dj;
      st.blk.resize(6 * blk);
      kernel::coulomb_2c_deriv(sa, sb, opt.omega, S.ang, st.ws, st.blk.data());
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
