// Integral-direct J / K builds (bite/fock.hpp).
//
// Unique shell quartets (P|Q), P = (I,J) >= Q = (K,L) over the shell pairs that survive screening, are
// enumerated in the linear order p(p+1)/2 + q and cut into fixed chunks of about equal estimated cost
// (independent of the thread count). A chunk accumulates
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
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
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

}  // namespace

void build_jk(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt) {
  const Shells O(orb);
  const size_t n = O.nbf, n2 = n * n;
  require_ptr(D, ndens * n2, "density");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || (!wantJ && !wantK)) return;
  const int nt = opt.nthreads;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;

  // symmetrised densities and shell-block maxima. nonsymmetric_k: the antisymmetric parts follow as ndens
  // further densities that only K sees; the four K updates below then give Kacc[Da], and the mirror images of
  // the quartet contribute -Kacc[Da]^T instead of +Kacc[Ds]^T (see the final loop).
  const bool nsk = wantK && opt.nonsymmetric_k && any_nonsymmetric(D, ndens, n);  // symmetric input: default path
  const size_t ndk = nsk ? 2 * ndens : ndens;
  std::vector<double> Ds(ndk * n2);
  for (size_t d = 0; d < ndens; ++d)
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        Ds[d * n2 + a * n + b] = 0.5 * (D[d * n2 + a * n + b] + D[d * n2 + b * n + a]);
        if (nsk) Ds[(ndens + d) * n2 + a * n + b] = 0.5 * (D[d * n2 + a * n + b] - D[d * n2 + b * n + a]);
      }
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
  double total = 0.0;
  for (double c : rowcost) total += c;
  const std::uint64_t nchunk = std::clamp<std::uint64_t>(NQ / 64, 1, kMaxChunks);
  const double target = total / static_cast<double>(nchunk);
  std::vector<std::uint64_t> bounds{0};
  {
    double acc = 0.0;
    for (std::uint64_t p = 0; p < K_; ++p) {
      if (acc + rowcost[p] < target) {
        acc += rowcost[p];
        continue;
      }
      const Bra b = bra(p);
      for (std::uint64_t q = 0; q <= p; ++q) {
        acc += qcost(b, p, q);
        if (acc >= target) {
          bounds.push_back(tri(p) + q + 1);
          acc = 0.0;
        }
      }
    }
    if (bounds.back() != NQ) bounds.push_back(NQ);
  }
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
    double* buf = fold.acquire();
    auto quartet = [&](const Bra& br, size_t p, size_t q) {
      {
        if (skip(br, q)) return;
        const PairIJ bra = all[kept[p]], ket = all[kept[q]];
        const size_t I = bra.i, Jn = bra.j, Kn = ket.i, Ln = ket.j;
        const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
        const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
        const size_t nel = di * dj * dk * dl, skl = dk * dl;
        st.blk.resize(nel);
        double* v = st.blk.data();
        kernel::coulomb_4c(tab.d[kept[p]], tab.d[kept[q]], opt.omega, st.ws, v);
        const double deg = (I != Jn ? 2.0 : 1.0) * (Kn != Ln ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0);
        if (deg != 1.0)
          for (size_t e = 0; e < nel; ++e) v[e] *= deg;
        // updates go straight into the chunk buffer (rows of length n; the d loop runs along rows)
        for (size_t d = 0; d < ndk; ++d) {
          const bool doJ = wantJ && d < ndens;
          const double* Dd = Ds.data() + d * n2;
          double* Ja = buf + d * n2;  // used only if doJ
          double* Ka = buf + lenJ + d * n2;
          for (size_t a = 0; a < di; ++a) {
            const size_t ia = oi + a;
            for (size_t b = 0; b < dj; ++b) {
              const size_t ib = oj + b;
              const double* vab = v + (a * dj + b) * skl;
              if (doJ) {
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
              if (wantK) {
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
                    sac += x * Db[ol + dd];      // K[a][c] += (ab|cd) D[b][d]
                    sbc += x * Da[ol + dd];      // K[b][c] += (ab|cd) D[a][d]
                    Krb[ol + dd] += x * dac;     // K[b][d] += (ab|cd) D[a][c]
                    Kra[ol + dd] += x * dbc;     // K[a][d] += (ab|cd) D[b][c]
                  }
                  Kra[kc] += sac;
                  Krb[kc] += sbc;
                }
              }
            }
          }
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

  for (size_t d = 0; d < ndens; ++d)
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        if (wantJ) {
          const double* A = acc.data() + d * n2;
          J[d * n2 + a * n + b] = 0.25 * (A[a * n + b] + A[b * n + a]);
        }
        if (wantK) {
          const double* A = acc.data() + lenJ + d * n2;
          K[d * n2 + a * n + b] = 0.125 * (A[a * n + b] + A[b * n + a]);
          if (nsk) {
            const double* B = A + ndens * n2;  // antisymmetric part
            K[d * n2 + a * n + b] += 0.125 * (B[a * n + b] - B[b * n + a]);
          }
        }
      }
}

namespace drv {
// build_jk before the thread-scaling rework (2026-11-28), unchanged; only bite_bench calls it (same-binary
// A/B in suite scf, cases "build_jk scaling"). Remove once the A/B is no longer wanted.
void build_jk_v0(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt);
void build_jk_v0(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt) {
  const Shells O(orb);
  const size_t n = O.nbf, n2 = n * n;
  require_ptr(D, ndens * n2, "density");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || (!wantJ && !wantK)) return;
  const int nt = opt.nthreads;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;

  // symmetrised densities and shell-block maxima. nonsymmetric_k: the antisymmetric parts follow as ndens
  // further densities that only K sees; the four K updates below then give Kacc[Da], and the mirror images of
  // the quartet contribute -Kacc[Da]^T instead of +Kacc[Ds]^T (see the final loop).
  const bool nsk = wantK && opt.nonsymmetric_k && any_nonsymmetric(D, ndens, n);  // symmetric input: default path
  const size_t ndk = nsk ? 2 * ndens : ndens;
  std::vector<double> Ds(ndk * n2);
  for (size_t d = 0; d < ndens; ++d)
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        Ds[d * n2 + a * n + b] = 0.5 * (D[d * n2 + a * n + b] + D[d * n2 + b * n + a]);
        if (nsk) Ds[(ndens + d) * n2 + a * n + b] = 0.5 * (D[d * n2 + a * n + b] - D[d * n2 + b * n + a]);
      }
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

  std::vector<double> pcost(K_);
  for (size_t p = 0; p < K_; ++p) {
    const PairIJ pr = all[kept[p]];
    pcost[p] = O.cost(pr.i) * O.cost(pr.j);
  }
  auto weight = [&](const PairIJ& b, const PairIJ& k) {
    double w = 0.0;
    if (wantJ) w = std::max(Dmax[b.i * ns + b.j], Dmax[k.i * ns + k.j]);
    if (wantK)
      w = std::max({w, Dmax[b.i * ns + k.i], Dmax[b.i * ns + k.j], Dmax[b.j * ns + k.i], Dmax[b.j * ns + k.j]});
    return w;
  };
  auto skip = [&](size_t p, size_t q) {
    if (!scr) return false;
    const double qq = tab.q[kept[p]] * tab.q[kept[q]];
    return qq * std::min(1.0, weight(all[kept[p]], all[kept[q]])) < tau;
  };
  auto qcost = [&](size_t p, size_t q) { return pcost[p] * pcost[q] * (skip(p, q) ? 0.01 : 1.0); };

  // fixed chunks of the linear quartet order (thread-count independent)
  const std::uint64_t NQ = tri(K_);
  std::vector<double> rowcost(K_, 0.0);
  parallel_for(K_, nt, [&](size_t p, ThreadState&) {
    double c = 0.0;
    for (size_t q = 0; q <= p; ++q) c += qcost(p, q);
    rowcost[p] = c;
  });
  double total = 0.0;
  for (double c : rowcost) total += c;
  const std::uint64_t nchunk = std::clamp<std::uint64_t>(NQ / 64, 1, kMaxChunks);
  const double target = total / static_cast<double>(nchunk);
  std::vector<std::uint64_t> bounds{0};
  {
    double acc = 0.0;
    for (std::uint64_t p = 0; p < K_; ++p) {
      if (acc + rowcost[p] < target) {
        acc += rowcost[p];
        continue;
      }
      for (std::uint64_t q = 0; q <= p; ++q) {
        acc += qcost(p, q);
        if (acc >= target) {
          bounds.push_back(tri(p) + q + 1);
          acc = 0.0;
        }
      }
    }
    if (bounds.back() != NQ) bounds.push_back(NQ);
  }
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
    double* buf = fold.acquire();
    auto quartet = [&](size_t p, size_t q) {
      {
        if (skip(p, q)) return;
        const PairIJ bra = all[kept[p]], ket = all[kept[q]];
        const size_t I = bra.i, Jn = bra.j, Kn = ket.i, Ln = ket.j;
        const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
        const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
        const size_t nel = di * dj * dk * dl, skl = dk * dl;
        st.blk.resize(nel);
        double* v = st.blk.data();
        kernel::coulomb_4c(tab.d[kept[p]], tab.d[kept[q]], opt.omega, st.ws, v);
        const double deg = (I != Jn ? 2.0 : 1.0) * (Kn != Ln ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0);
        if (deg != 1.0)
          for (size_t e = 0; e < nel; ++e) v[e] *= deg;
        // updates go straight into the chunk buffer (rows of length n; the d loop runs along rows)
        for (size_t d = 0; d < ndk; ++d) {
          const bool doJ = wantJ && d < ndens;
          const double* Dd = Ds.data() + d * n2;
          double* Ja = buf + d * n2;  // used only if doJ
          double* Ka = buf + lenJ + d * n2;
          for (size_t a = 0; a < di; ++a) {
            const size_t ia = oi + a;
            for (size_t b = 0; b < dj; ++b) {
              const size_t ib = oj + b;
              const double* vab = v + (a * dj + b) * skl;
              if (doJ) {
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
              if (wantK) {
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
                    sac += x * Db[ol + dd];      // K[a][c] += (ab|cd) D[b][d]
                    sbc += x * Da[ol + dd];      // K[b][c] += (ab|cd) D[a][d]
                    Krb[ol + dd] += x * dac;     // K[b][d] += (ab|cd) D[a][c]
                    Kra[ol + dd] += x * dbc;     // K[a][d] += (ab|cd) D[b][c]
                  }
                  Kra[kc] += sac;
                  Krb[kc] += sbc;
                }
              }
            }
          }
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
        for (std::uint64_t q = lo; q < hi; ++q) quartet(static_cast<size_t>(p), static_cast<size_t>(q));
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

  for (size_t d = 0; d < ndens; ++d)
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        if (wantJ) {
          const double* A = acc.data() + d * n2;
          J[d * n2 + a * n + b] = 0.25 * (A[a * n + b] + A[b * n + a]);
        }
        if (wantK) {
          const double* A = acc.data() + lenJ + d * n2;
          K[d * n2 + a * n + b] = 0.125 * (A[a * n + b] + A[b * n + a]);
          if (nsk) {
            const double* B = A + ndens * n2;  // antisymmetric part
            K[d * n2 + a * n + b] += 0.125 * (B[a * n + b] - B[b * n + a]);
          }
        }
      }
}
}  // namespace drv

JKResult build_jk(const Basis& orb, std::span<const double> D, bool want_j, bool want_k, const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("bite::build_jk: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  JKResult r;
  if (want_j) r.J.assign(nd * n2, 0.0);
  if (want_k) r.K.assign(nd * n2, 0.0);
  build_jk(orb, nd, D.data(), want_j ? r.J.data() : nullptr, want_k ? r.K.data() : nullptr, opt);
  return r;
}

}  // namespace bite
