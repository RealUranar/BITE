// Integral-direct J / K builds (bite/fock.hpp).
//
// Unique shell quartets (P|Q), P = (I,J) >= Q = (K,L) over the shell pairs that survive screening, are
// enumerated in the linear order p(p+1)/2 + q and cut into fixed chunks whose estimated cost tapers from 1.6
// to 0.4 times the mean (independent of the thread count; short chunks last). A chunk accumulates
//     Jacc[ab] += f (ab|cd) D_cd,  Jacc[cd] += f (ab|cd) D_ab,
//     Kacc[ac] += f (ab|cd) D_bd,  Kacc[bd] += f (ab|cd) D_ac,  Kacc[ad] += f (ab|cd) D_bc,  Kacc[bc] += f (ab|cd) D_ad
// with the degeneracy f = (I!=J ? 2 : 1)(K!=L ? 2 : 1)(P!=Q ? 2 : 1) of the quartet's orbit, into its own
// buffer; buffers are folded in chunk order (drivers/contracted_detail.hpp, OrderedFold), and finally
//     J = (Jacc + Jacc^T) / 4,   K = (Kacc + Kacc^T) / 8.
// (Each element of a full quartet block is visited once per orbit member it represents; the transposes
// collect the mirror images.) Bit-identical for every thread count.
// Memory: at most max(1, ExecOptions::buffer_bytes / (8 (lenJ + lenK))) chunk buffers exist at a time (a chunk
// waits until the chunk `window` places before it has been folded), independent of the thread count.
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/screening.hpp"
#include "bite/fock.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using std::size_t;

constexpr std::uint64_t kMaxChunks = 512;
constexpr std::uint64_t kTile = 32;  // ket pairs per cache tile inside a chunk

inline std::uint64_t tri(std::uint64_t p) { return p * (p + 1) / 2; }

/// row p of linear quartet index L = p(p+1)/2 + q, q <= p
inline std::uint64_t row_of(std::uint64_t L) {
  auto p = static_cast<std::uint64_t>((std::sqrt(8.0 * static_cast<double>(L) + 1.0) - 1.0) / 2.0);
  while (tri(p) > L) --p;
  while (tri(p + 1) <= L) ++p;
  return p;
}

/// Where one density's quartet update reads and writes: n x n planes, row length n, shell offsets and dims.
struct UpdateArgs {
  size_t n, di, dj, dk, dl, oi, oj, ok, ol;
  const double* v;  // the degeneracy-scaled block (ab|cd), di x dj x dk x dl
  const double* D;  // density plane
  double* Ja;       // J plane of the chunk buffer, nullptr: no J for this density
  double* Ka;       // K plane of the chunk buffer, nullptr: no K
};

/// Adds one quartet's J / K contributions for one density plane (formulas in the head comment). DK / DL > 0 fix
/// the ket dims at compile time (0: run-time u.dk / u.dl). The operations and their order are the same for
/// every instantiation, so the results are bit-identical to the run-time form.
template <size_t DK, size_t DL>
void quartet_update(const UpdateArgs& u) {
  const size_t n = u.n, di = u.di, dj = u.dj, dk = DK ? DK : u.dk, dl = DL ? DL : u.dl, skl = dk * dl;
  const size_t oi = u.oi, oj = u.oj, ok = u.ok, ol = u.ol;
  const double* Dd = u.D;
  double* Ja = u.Ja;
  double* Ka = u.Ka;
  for (size_t a = 0; a < di; ++a) {
    const size_t ia = oi + a;
    for (size_t b = 0; b < dj; ++b) {
      const size_t ib = oj + b;
      const double* vab = u.v + (a * dj + b) * skl;
      if (Ja) {
        const double dab = Dd[ia * n + ib];
        double s = 0.0;
        for (size_t cc = 0; cc < dk; ++cc) {
          const double* vr = vab + cc * dl;
          const double* Dr = Dd + (ok + cc) * n + ol;
          double* Jr = Ja + (ok + cc) * n + ol;
          for (size_t dd = 0; dd < dl; ++dd) {
            s += vr[dd] * Dr[dd];
            Jr[dd] += vr[dd] * dab;
          }
        }
        Ja[ia * n + ib] += s;
      }
      if (Ka) {
        const double* Da = Dd + ia * n;  // row a
        const double* Db = Dd + ib * n;  // row b
        double* Kra = Ka + ia * n;
        double* Krb = Ka + ib * n;
        for (size_t cc = 0; cc < dk; ++cc) {
          const size_t kc = ok + cc;
          const double* vr = vab + cc * dl;
          const double dac = Da[kc], dbc = Db[kc];
          double sac = 0.0, sbc = 0.0;
          for (size_t dd = 0; dd < dl; ++dd) {
            const double x = vr[dd];
            sac += x * Db[ol + dd];   // K[a][c] += (ab|cd) D[b][d]
            sbc += x * Da[ol + dd];   // K[b][c] += (ab|cd) D[a][d]
            Krb[ol + dd] += x * dac;  // K[b][d] += (ab|cd) D[a][c]
            Kra[ol + dd] += x * dbc;  // K[a][d] += (ab|cd) D[b][c]
          }
          Kra[kc] += sac;
          Krb[kc] += sbc;
        }
      }
    }
  }
}

// Ket dims fixed at compile time for s, p, spherical d and cartesian d (1, 3, 5, 6). With run-time trip counts
// the inner loops of one to six iterations were dominated by loop overhead and mispredicted exits (synthetic
// water18-like quartets, AKL007 head node 2026-12-10: 6.6 -> 3.8 ns per integral; fixing di / dj as well gave
// only 3.7). Other dims take the run-time form.
using UpdateFn = void (*)(const UpdateArgs&);
constexpr size_t kFixedDims[4] = {1, 3, 5, 6};
template <size_t C>
constexpr UpdateFn fixed_update() {
  return &quartet_update<kFixedDims[C / 4], kFixedDims[C % 4]>;
}
template <size_t... C>
constexpr std::array<UpdateFn, sizeof...(C)> fixed_updates(std::index_sequence<C...>) {
  return {fixed_update<C>()...};
}
constexpr std::array<UpdateFn, 16> kFixedUpdates = fixed_updates(std::make_index_sequence<16>{});

inline int fixed_dim_index(size_t d) {
  for (int i = 0; i < 4; ++i)
    if (kFixedDims[i] == d) return i;
  return -1;
}

inline UpdateFn update_for(size_t dk, size_t dl) {
  const int k = fixed_dim_index(dk), l = fixed_dim_index(dl);
  return k < 0 || l < 0 ? &quartet_update<0, 0> : kFixedUpdates[static_cast<size_t>(k * 4 + l)];
}

}  // namespace

void build_jk(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::build_jk");
  const Shells O(orb);
  const size_t n = O.nbf, n2 = n * n;
  require_ptr(D, ndens * n2, "density");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || (!wantJ && !wantK)) return;
  const int nt = opt.nthreads;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;

  // Only K sees the extra antisymmetric planes. Its quartet images contribute -Kacc[Da]^T,
  // while the images of the symmetric parts contribute +Kacc[Ds]^T.
  const JKDensityParts densities(D, ndens, n, wantK && opt.nonsymmetric_k);
  const size_t ndk = densities.count;
  const auto& Ds = densities.values;
  const size_t ns = O.size();
  std::vector<double> Dmax(ns * ns, 0.0);
  parallel_for(ns, nt, [&](size_t I, ThreadState&) {
    for (size_t Jn = 0; Jn < ns; ++Jn) {
      double w = 0.0;
      for (size_t d = 0; d < ndk; ++d)
        for (size_t a = 0; a < O.dim[I]; ++a) {
          const double* row = Ds.data() + d * n2 + (O.v[I].offset + a) * n + O.v[Jn].offset;
          for (size_t b = 0; b < O.dim[Jn]; ++b) w = std::max(w, std::fabs(row[b]));
        }
      Dmax[I * ns + Jn] = w;
    }
  });
  double wglob = 0.0;
  for (double w : Dmax) wglob = std::max(wglob, w);

  // shell pairs (natural order) with pair data and Schwarz factors
  std::vector<PairIJ> all;
  all.reserve(ns * (ns + 1) / 2);
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const PairTable tab(O, all, nt, scr, opt.omega);
  double qmax = 0.0;
  for (double q : tab.q) qmax = std::max(qmax, q);
  std::vector<std::uint32_t> kept;  // indices into `all`
  for (size_t p = 0; p < all.size(); ++p)
    if (!scr || tab.q[p] * qmax * std::min(1.0, wglob) >= tau) kept.push_back(static_cast<std::uint32_t>(p));
  const std::uint64_t K_ = kept.size();

  // per kept pair, contiguous: cost weight, Schwarz factor, shells, density weight of the pair block itself
  std::vector<double> pcost(K_), kq(K_, 0.0), kd(K_);
  std::vector<std::uint32_t> ki(K_), kj(K_);
  for (size_t p = 0; p < K_; ++p) {
    const PairIJ pr = all[kept[p]];
    pcost[p] = O.cost(pr.i) * O.cost(pr.j);
    if (scr) kq[p] = tab.q[kept[p]];
    ki[p] = pr.i;
    kj[p] = pr.j;
    kd[p] = Dmax[pr.i * ns + pr.j];
  }
  // Quartet (p, q) is skipped if Q_p Q_q min(1, w) < tau, w = the largest density block it touches (J: the bra
  // and the ket pair block; K: the four cross blocks). The test runs twice per quartet (cost model, chunk loop),
  // so the bra part is hoisted out of the ket loop (Bra). Max is exact: the decisions are those of the plain form.
  struct Bra {
    double q, d;
    const double *ri, *rj;  // Dmax rows of the bra shells
  };
  auto bra = [&](size_t p) { return Bra{kq[p], kd[p], Dmax.data() + ki[p] * ns, Dmax.data() + kj[p] * ns}; };
  auto skip = [&](const Bra& b, size_t q) {
    if (!scr) return false;
    double w = wantJ ? std::max(b.d, kd[q]) : 0.0;
    if (wantK) {
      const std::uint32_t c = ki[q], e = kj[q];
      w = std::max(w, std::max(std::max(b.ri[c], b.ri[e]), std::max(b.rj[c], b.rj[e])));
    }
    return b.q * kq[q] * std::min(1.0, w) < tau;
  };
  auto qcost = [&](const Bra& b, size_t p, size_t q) { return pcost[p] * pcost[q] * (skip(b, q) ? 0.01 : 1.0); };

  // fixed chunks of the linear quartet order (thread-count independent)
  const std::uint64_t NQ = tri(K_);
  std::vector<double> rowcost(K_, 0.0);
  parallel_for(K_, nt, [&](size_t p, ThreadState&) {
    const Bra b = bra(p);
    double c = 0.0;
    for (size_t q = 0; q <= p; ++q) c += qcost(b, p, q);
    rowcost[p] = c;
  });
  // rowstart[p] = estimated cost of the rows before p (rowstart[K_] = total)
  std::vector<double> rowstart(K_ + 1);
  double total = 0.0;
  for (std::uint64_t p = 0; p < K_; ++p) {
    rowstart[p] = total;
    total += rowcost[p];
  }
  rowstart[K_] = total;
  // Chunk k (1 <= k < nchunk) ends after the first quartet at which the running cost reaches
  // goal(k) = total G(k / nchunk), G(x) = (x - 3/8 x^2) / (5/8): the estimated chunk cost falls linearly from
  // 1.6 to 0.4 times the mean, so the chunks that are handed out last (the tail of the dynamic schedule) are
  // short. Each cut depends only on the cost estimates, never on the thread count, and is found independently
  // of the others (in parallel: a serial scan was 2-3 % of the wall time at 32 threads, AKL007 2026-12-10).
  // Within row p the running cost is rowstart[p] + c with c summed from q = 0 as in rowcost[p], so at q = p it
  // equals rowstart[p + 1] bit for bit and the cut is always found in the row the search picked.
  const std::uint64_t nchunk = std::clamp<std::uint64_t>(NQ / 64, 1, kMaxChunks);
  std::vector<std::uint64_t> cut(static_cast<size_t>(nchunk - 1), NQ);
  parallel_for(cut.size(), nt, [&](size_t k1, ThreadState&) {
    const double x = static_cast<double>(k1 + 1) / static_cast<double>(nchunk);
    const double goal = total * (x - 0.375 * x * x) / 0.625;
    // first row p with rowstart[p + 1] >= goal
    const auto it = std::lower_bound(rowstart.begin() + 1, rowstart.end(), goal);
    if (it == rowstart.end()) return;  // goal above the total (rounding): no cut
    const std::uint64_t p = static_cast<std::uint64_t>(it - rowstart.begin()) - 1;
    const Bra b = bra(p);
    double c = 0.0;
    for (std::uint64_t q = 0; q <= p; ++q) {
      c += qcost(b, p, q);
      if (rowstart[p] + c >= goal) {
        cut[k1] = tri(p) + q + 1;
        return;
      }
    }
  });
  std::vector<std::uint64_t> bounds{0};
  for (std::uint64_t L : cut)
    if (L > bounds.back() && L < NQ) bounds.push_back(L);  // cuts are non-decreasing; drop repeats
  if (bounds.back() != NQ) bounds.push_back(NQ);
  const size_t nch = bounds.size() - 1;

  const size_t lenJ = wantJ ? ndens * n2 : 0, lenK = wantK ? ndk * n2 : 0;
  std::vector<double> acc(lenJ + lenK, 0.0);
  OrderedFold fold(nch, lenJ + lenK, acc.data());
  // Memory bound: chunk c may start only once chunk c - window has been folded, so at most `window` chunk
  // buffers exist at a time (window = opt.buffer_bytes / buffer size, >= 1). Chunks are handed out in
  // increasing order, so the oldest unfolded chunk is always running (never waiting): no deadlock. The window
  // decides only WHEN a chunk runs, never what it adds or in which order buffers are folded.
  const size_t buf_bytes = std::max<size_t>(1, (lenJ + lenK) * sizeof(double));
  const size_t window = std::max<size_t>(1, opt.buffer_bytes / buf_bytes);
  std::mutex wmtx;
  std::condition_variable wcv;
  std::vector<char> finished(nch, 0);
  size_t folded = 0;
  bool aborted = false;
  auto chunk_body = [&](size_t c, ThreadState& st) {
    // shortcut: every chunk zeroes and folds whole n x n J and K planes (1 % of the thread time, water18 at 32
    // threads). A shell-pair-blocked layout of the planes and buffers (contiguous quartet blocks) was measured
    // bit-identical but no faster (synthetic update 6.9 against 6.6 ns per integral; build_jk at 24 threads
    // 1.01-1.03 times, inside the noise; AKL007 2026-12-10): the update cost was loop overhead, not locality
    double* buf = fold.acquire();
    auto quartet = [&](const Bra& br, size_t p, size_t q) {
      {
        if (skip(br, q)) return;
        const PairIJ bra = all[kept[p]], ket = all[kept[q]];
        const size_t I = bra.i, Jn = bra.j, Kn = ket.i, Ln = ket.j;
        const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
        const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
        const size_t nel = di * dj * dk * dl;
        st.blk.resize(nel);
        double* v = st.blk.data();
        kernel::coulomb_4c(tab.d[kept[p]], tab.d[kept[q]], opt.omega, st.ws, v);
        const double deg = (I != Jn ? 2.0 : 1.0) * (Kn != Ln ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0);
        if (deg != 1.0)
          for (size_t e = 0; e < nel; ++e) v[e] *= deg;
        // updates go straight into the chunk buffer (rows of length n; the d loop runs along rows)
        const UpdateFn update = update_for(dk, dl);
        UpdateArgs u{n, di, dj, dk, dl, oi, oj, ok, ol, v, nullptr, nullptr, nullptr};
        for (size_t d = 0; d < ndk; ++d) {
          u.D = Ds.data() + d * n2;
          u.Ja = wantJ && d < ndens ? buf + d * n2 : nullptr;
          u.Ka = wantK ? buf + lenJ + d * n2 : nullptr;
          update(u);
        }
      }
    };
    // the chunk's quartets [L0, L1) in tiles of kTile ket pairs (ket pair data stays in cache while the
    // bra rows pass over it); the order is fixed by the chunk alone
    const std::uint64_t L0 = bounds[c], L1 = bounds[c + 1];
    const std::uint64_t p0 = row_of(L0), q0 = L0 - tri(p0);
    const std::uint64_t pl = row_of(L1 - 1), ql = L1 - 1 - tri(pl);
    for (std::uint64_t qb = 0; qb <= pl; qb += kTile)
      for (std::uint64_t p = p0; p <= pl; ++p) {
        const std::uint64_t lo = std::max(qb, p == p0 ? q0 : std::uint64_t{0});
        const std::uint64_t hi = std::min(qb + kTile, p == pl ? ql + 1 : p + 1);
        if (lo >= hi) continue;
        const Bra br = bra(static_cast<size_t>(p));
        for (std::uint64_t q = lo; q < hi; ++q) quartet(br, static_cast<size_t>(p), static_cast<size_t>(q));
      }
    fold.submit(c, buf);
  };
  parallel_tasks(nch, nt, [&](size_t c, ThreadState& st) {
    {
      std::unique_lock<std::mutex> lk(wmtx);
      wcv.wait(lk, [&] { return aborted || c < folded + window; });
      if (aborted) return;  // another chunk threw; parallel_tasks rethrows its exception
    }
    try {
      chunk_body(c, st);
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(wmtx);
        aborted = true;
      }
      wcv.notify_all();
      throw;
    }
    {
      std::lock_guard<std::mutex> lk(wmtx);
      finished[c] = 1;
      while (folded < nch && finished[folded]) ++folded;
    }
    wcv.notify_all();
  });

  for (size_t d = 0; d < ndens; ++d) {
    const size_t plane = densities.antisymmetric_plane(d);
    const double* anti = plane == JKDensityParts::symmetric_only ? nullptr : acc.data() + lenJ + plane * n2;
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        if (wantJ) {
          const double* A = acc.data() + d * n2;
          J[d * n2 + a * n + b] = 0.25 * (A[a * n + b] + A[b * n + a]);
        }
        if (wantK) {
          const double* A = acc.data() + lenJ + d * n2;
          K[d * n2 + a * n + b] = 0.125 * (A[a * n + b] + A[b * n + a]);
          if (anti) K[d * n2 + a * n + b] += 0.125 * (anti[a * n + b] - anti[b * n + a]);
        }
      }
  }
}

JKResult build_jk(const Basis& orb, std::span<const double> D, bool want_j, bool want_k, const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("bite::build_jk: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  JKResult r;
  if (want_j) r.J = detail::result_buffer({nd, n2});
  if (want_k) r.K = detail::result_buffer({nd, n2});
  build_jk(orb, nd, D.data(), want_j ? r.J.data() : nullptr, want_k ? r.K.data() : nullptr, opt);
  return r;
}

}  // namespace bite
