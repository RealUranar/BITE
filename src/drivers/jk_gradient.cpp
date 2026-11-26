// Density-contracted four-centre J/K nuclear gradient (gtoint/derivatives.hpp, coulomb_4c_gradient).
//
// Quartet enumeration, fixed chunks and screening follow jk_direct.cpp: unique shell quartets (P|Q),
// P = (I,J) >= Q = (K,L) over the kept shell pairs, linear order p(p+1)/2 + q, cut into fixed chunks of about
// equal estimated cost (independent of the thread count). For a unique quartet with orbit degeneracy
// f = (I!=J ? 2 : 1)(K!=L ? 2 : 1)(P!=Q ? 2 : 1) the 8 permutational images of every element carry the same
// total atom derivative, so the quartet contributes
//     f * sum_{abcd} Wavg(abcd) d(ab|cd)/dR,
//     Wavg = sum_t cj/2 (A_ab B_cd + A_cd B_ab) + ck/4 (A_ac B_bd + A_bc B_ad + A_ad B_bc + A_bd B_ac)
// (A, B: symmetrised Da[t], Db[t]; Wavg is the average of the weight over the 8 images). Derivatives: A and
// B from one (dAB ab|cd) kernel call, C from (ab|dC cd), D = -(A + B + C) on the contracted gradient pieces.
// Every chunk sums into its own [natom][3] slot; slots are added in chunk order: bit-identical for every
// thread count.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "gtoint/derivatives.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

namespace gtoint {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using kernel::Workspace;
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

/// sqrt(max diagonal of (v|v)) of a pair-data view (plain pair or derivative view): exact Schwarz factor
double view_schwarz(const kernel::ShellPairData& v, double omega, Workspace& ws) {
  if (v.nprim == 0 || v.E == nullptr) return 0.0;
  Workspace::Scope sc(ws);
  double* dg = ws.alloc(static_cast<size_t>(v.nrows));
  kernel::coulomb_4c_diag(v, omega, ws, dg);
  double m = 0.0;
  for (int r = 0; r < v.nrows; ++r) m = std::max(m, std::fabs(dg[r]));
  return std::sqrt(m);
}

void check_atoms(const Shells& S, int natom) {
  if (natom < 0) throw std::invalid_argument("gtoint: natom must be >= 0");
  for (size_t i = 0; i < S.size(); ++i) {
    const int a = S.v[i].atom;
    if (a < 0)
      throw std::invalid_argument("gtoint: coulomb_4c gradient: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (a >= natom)
      throw std::invalid_argument("gtoint: coulomb_4c gradient: shell " + std::to_string(i) + " atom index " +
                                  std::to_string(a) + " >= natom");
    if (S.v[i].l > kernel::deriv_max_l)
      throw std::invalid_argument("gtoint: derivatives need shells with l <= " + std::to_string(kernel::deriv_max_l));
  }
}

}  // namespace

void coulomb_4c_gradient(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                         const double* ck, int natom, double* out, const ExecOptions& opt) {
  const Shells O(orb);
  check_atoms(O, natom);
  const size_t n = O.nbf, n2 = n * n, g3 = 3 * static_cast<size_t>(natom);
  require_ptr(out, g3, "output");
  std::fill(out, out + g3, 0.0);
  if (nterm == 0 || n == 0 || g3 == 0 || (cj == nullptr && ck == nullptr)) return;
  require_ptr(Da, nterm * n2, "Da");
  require_ptr(Db, nterm * n2, "Db");
  const int nt = opt.nthreads;
  const double tau = screen_threshold(opt);
  const bool scr = tau > 0.0;

  // symmetrised densities (the K part of a non-symmetric density is that of its symmetric part), the
  // per-term weights cj/2, ck/4 of the image average, and shell-block maxima for the screening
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
  const size_t ns = O.size();
  std::vector<double> Am(nterm * ns * ns, 0.0), Bm(nterm * ns * ns, 0.0);
  double wglob = 0.0;  // >= Wavg of every element
  if (scr) {
    parallel_for(ns, nt, [&](size_t I, ThreadState&) {
      for (size_t t = 0; t < nterm; ++t)
        for (size_t Jn = 0; Jn < ns; ++Jn) {
          double wa = 0.0, wb = 0.0;
          for (size_t a = 0; a < O.dim[I]; ++a) {
            const size_t r = t * n2 + (O.v[I].offset + a) * n + O.v[Jn].offset;
            for (size_t b = 0; b < O.dim[Jn]; ++b) {
              wa = std::max(wa, std::fabs(A[r + b]));
              wb = std::max(wb, std::fabs(B[r + b]));
            }
          }
          Am[(t * ns + I) * ns + Jn] = wa;
          Bm[(t * ns + I) * ns + Jn] = wb;
        }
    });
    for (size_t t = 0; t < nterm; ++t) {
      double ma = 0.0, mb = 0.0;
      for (size_t e = 0; e < ns * ns; ++e) {
        ma = std::max(ma, Am[t * ns * ns + e]);
        mb = std::max(mb, Bm[t * ns * ns + e]);
      }
      wglob += 2.0 * (std::fabs(hj[t]) + 2.0 * std::fabs(hk[t])) * ma * mb;
    }
  }

  // shell pairs (natural order): derivative pair data and exact Schwarz factors of the pair (q) and of its
  // A / B derivatives (qd = max(||dA a b||, ||a dB b||))
  std::vector<PairIJ> all;
  all.reserve(ns * (ns + 1) / 2);
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const size_t np = all.size();
  std::vector<kernel::DerivPair> dp(np);
  std::vector<drv::PooledArena> arena(std::min<size_t>(np, 64));
  // shortcut: da, db and dab are built for every pair although the bra role needs only dab and the ket role
  // only da (about 1.5x the pair-data memory of the minimum); split the table if memory matters.
  parallel_tasks(arena.size(), nt, [&](size_t c, ThreadState&) {
    for (size_t p = c; p < np; p += arena.size())
      dp[p] = kernel::make_deriv_pair(O.v[all[p].i], O.v[all[p].j], O.ang, kernel::kPairNeedA | kernel::kPairNeedB,
                                      *arena[c]);
  });
  std::vector<double> q(scr ? np : 0), qd(scr ? np : 0);
  double qmax = 0.0, qdmax = 0.0;
  if (scr) {
    parallel_for(np, nt, [&](size_t p, ThreadState& st) {
      q[p] = view_schwarz(dp[p].base, opt.omega, st.ws);
      qd[p] = view_schwarz(dp[p].dab, opt.omega, st.ws);
    });
    for (size_t p = 0; p < np; ++p) {
      qmax = std::max(qmax, q[p]);
      qdmax = std::max(qdmax, qd[p]);
    }
  }
  std::vector<std::uint32_t> kept;  // indices into `all`
  for (size_t p = 0; p < np; ++p)
    if (!scr || std::max(qd[p] * qmax, q[p] * qdmax) * wglob >= tau) kept.push_back(static_cast<std::uint32_t>(p));
  const std::uint64_t K_ = kept.size();

  // per-element bound of |Wavg d(ab|cd)/dX|: Schwarz (exact factors, positive definite operator) x weight bound
  auto wmax = [&](const PairIJ& b, const PairIJ& k) {
    double w = 0.0;
    for (size_t t = 0; t < nterm; ++t) {
      const double* Mt = Am.data() + t * ns * ns;
      const double* Nt = Bm.data() + t * ns * ns;
      auto a = [&](size_t i, size_t j) { return Mt[i * ns + j]; };
      auto c = [&](size_t i, size_t j) { return Nt[i * ns + j]; };
      w += std::fabs(hj[t]) * (a(b.i, b.j) * c(k.i, k.j) + a(k.i, k.j) * c(b.i, b.j)) +
           std::fabs(hk[t]) * (a(b.i, k.i) * c(b.j, k.j) + a(b.j, k.i) * c(b.i, k.j) + a(b.i, k.j) * c(b.j, k.i) +
                               a(b.j, k.j) * c(b.i, k.i));
    }
    return w;
  };
  auto skip = [&](size_t p, size_t r) {
    if (!scr) return false;
    const size_t P = kept[p], R = kept[r];
    return std::max(qd[P] * q[R], q[P] * qd[R]) * wmax(all[P], all[R]) < tau;
  };
  std::vector<double> pcost(K_);
  for (size_t p = 0; p < K_; ++p) pcost[p] = O.cost(all[kept[p]].i) * O.cost(all[kept[p]].j);
  auto qcost = [&](size_t p, size_t r) { return pcost[p] * pcost[r] * (skip(p, r) ? 0.01 : 1.0); };

  // fixed chunks of the linear quartet order (thread-count independent; as jk_direct.cpp)
  const std::uint64_t NQ = tri(K_);
  if (NQ == 0) return;
  std::vector<double> rowcost(K_, 0.0);
  parallel_for(K_, nt, [&](size_t p, ThreadState&) {
    double c = 0.0;
    for (size_t r = 0; r <= p; ++r) c += qcost(p, r);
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
      for (std::uint64_t r = 0; r <= p; ++r) {
        acc += qcost(p, r);
        if (acc >= target) {
          bounds.push_back(tri(p) + r + 1);
          acc = 0.0;
        }
      }
    }
    if (bounds.back() != NQ) bounds.push_back(NQ);
  }
  const size_t nch = bounds.size() - 1;
  std::vector<double> part(nch * g3, 0.0);

  parallel_tasks(nch, nt, [&](size_t ch, ThreadState& st) {
    double* g = part.data() + ch * g3;
    auto quartet = [&](size_t p, size_t r) {
      if (skip(p, r)) return;
      const PairIJ bra = all[kept[p]], ket = all[kept[r]];
      const kernel::DerivPair& ab = dp[kept[p]];
      const kernel::DerivPair& cd = dp[kept[r]];
      const size_t I = bra.i, Jn = bra.j, Kn = ket.i, Ln = ket.j;
      const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
      const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
      const size_t nab = di * dj, skl = dk * dl, nel = nab * skl;
      // image-averaged weights W[ab][cd]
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
      // (dA dB ab|cd): [6][nab][skl]; (ab|dC cd): [nab][3][skl]
      Workspace::Scope sc(st.ws);
      double* vab = st.ws.alloc(6 * nel);
      double* vc = st.ws.alloc(3 * nel);
      kernel::coulomb_4c(ab.dab, cd.base, opt.omega, st.ws, vab);
      kernel::coulomb_4c(ab.base, cd.da, opt.omega, st.ws, vc);
      double gx[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};  // centres A, B, C
      for (size_t cen = 0; cen < 2; ++cen)
        for (size_t x = 0; x < 3; ++x) {
          const double* v = vab + (cen * 3 + x) * nel;
          double s = 0.0;
          for (size_t e = 0; e < nel; ++e) s += W[e] * v[e];
          gx[cen][x] = s;
        }
      for (size_t x = 0; x < 3; ++x) {
        double s = 0.0;
        for (size_t row = 0; row < nab; ++row) {
          const double* v = vc + (row * 3 + x) * skl;
          const double* w = W + row * skl;
          for (size_t e = 0; e < skl; ++e) s += w[e] * v[e];
        }
        gx[2][x] = s;
      }
      const double deg = (I != Jn ? 2.0 : 1.0) * (Kn != Ln ? 2.0 : 1.0) * (p != r ? 2.0 : 1.0);
      const size_t at[4] = {static_cast<size_t>(O.v[I].atom), static_cast<size_t>(O.v[Jn].atom),
                            static_cast<size_t>(O.v[Kn].atom), static_cast<size_t>(O.v[Ln].atom)};
      for (size_t x = 0; x < 3; ++x) {
        const double gA = deg * gx[0][x], gB = deg * gx[1][x], gC = deg * gx[2][x];
        g[3 * at[0] + x] += gA;
        g[3 * at[1] + x] += gB;
        g[3 * at[2] + x] += gC;
        g[3 * at[3] + x] -= gA + gB + gC;  // translational invariance: D = -(A + B + C)
      }
    };
    // shortcut: the derivative block is formed and contracted with the dense weights W afterwards; contracting
    // the density into the Hermite expansion first (as coulomb_3c_gradient does) would avoid it for J.
    const std::uint64_t L0 = bounds[ch], L1 = bounds[ch + 1];
    const std::uint64_t p0 = row_of(L0), q0 = L0 - tri(p0);
    const std::uint64_t pl = row_of(L1 - 1), ql = L1 - 1 - tri(pl);
    for (std::uint64_t qb = 0; qb <= pl; qb += kTile)
      for (std::uint64_t p = p0; p <= pl; ++p) {
        const std::uint64_t lo = std::max(qb, p == p0 ? q0 : std::uint64_t{0});
        const std::uint64_t hi = std::min(qb + kTile, p == pl ? ql + 1 : p + 1);
        for (std::uint64_t r = lo; r < hi; ++r) quartet(static_cast<size_t>(p), static_cast<size_t>(r));
      }
  });
  for (size_t c = 0; c < nch; ++c)
    for (size_t e = 0; e < g3; ++e) out[e] += part[c * g3 + e];
}

std::vector<double> coulomb_4c_gradient(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                        std::span<const double> cj, std::span<const double> ck,
                                        const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !Da.empty() : Da.size() % n2 != 0)
    throw std::invalid_argument("gtoint::coulomb_4c_gradient: Da.size() is not a multiple of nbf^2");
  const size_t nterm = n2 == 0 ? 0 : Da.size() / n2;
  if (Db.size() != Da.size()) throw std::invalid_argument("gtoint::coulomb_4c_gradient: Db and Da differ in size");
  if ((!cj.empty() && cj.size() != nterm) || (!ck.empty() && ck.size() != nterm))
    throw std::invalid_argument("gtoint::coulomb_4c_gradient: cj / ck must be empty or have one entry per term");
  int m = -1;
  for (size_t i = 0; i < orb.nshell(); ++i) {
    const int a = orb.shell(i).atom;
    if (a < 0) throw std::invalid_argument("gtoint: gradient helpers need Shell::atom >= 0 on every shell");
    m = std::max(m, a);
  }
  std::vector<double> r(3 * static_cast<size_t>(m + 1));
  coulomb_4c_gradient(orb, nterm, Da.data(), Db.data(), cj.empty() ? nullptr : cj.data(),
                      ck.empty() ? nullptr : ck.data(), m + 1, r.data(), opt);
  return r;
}

}  // namespace gtoint
