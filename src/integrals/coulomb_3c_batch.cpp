// Batched three-centre Coulomb kernel (ab|c_i) for ONE bra pair and a LIST of auxiliary shells
// (kernels.hpp: coulomb_3c(const ShellPairData&, std::span<const ShellPairData* const>, ...)).
//
// Same formulas as coulomb_2c3c.cpp (McMurchie-Davidson, solid-harmonic Hermite kets):
//   (ab|c) = sum_{k in ab, k' in c} 2 pi^(5/2) / (p q sqrt(p+q))
//              sum_{h, h'} E_ab[k][h][row] (-1)^{lc} Int_j[f][h'] wj[j][k'] R_{h+h'}(alpha, P_k - C)
// but organised across auxiliary shells instead of per shell:
//   * auxiliary shells are grouped by angular momentum; a group is processed in chunks of nI shells.
//   * lanes = (bra primitive pair k, auxiliary primitive s), lane = k*S + s (S = primitives of the
//     chunk). R_{tuv}(alpha_lane, P_k - C_s) for all lanes with md::hermite_r_batch (SIMD across
//     lanes, Boys included), then scaled per lane by the prefactor (contraction weight folded in).
//   * contracted auxiliary shells: lanes of one shell are summed (R is linear in the prefactor).
//   * ket step, vectorised across the shells of the chunk:
//       W[k][h][f*nI + i] = sum_g Int[f][g] (q_i^j(g)) R_i[herm(h + h'_g)]
//   * ONE dense product for the whole chunk: C[row][f*nI + i] = sum_{k,h} E_ab[k][h][row] W[k][h][f*nI + i]
//   * C is scattered into the caller's [row][col_off[i] + f] layout.
// The arithmetic of every output element is independent of which other shells share its chunk
// (per-lane R is bit-identical to the scalar recursion, all reductions run in a fixed order and
// every GEMM element is the same FMA chain), so results do not depend on the list composition.
//
// Shells that do not fit the batch scheme (general contractions, contracted cartesian shells with
// several degree groups) are evaluated one by one with the single-shell kernel.
// Note: hot loops keep bounds in locals and use __restrict (clang-cl compiles with -fno-strict-aliasing).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace gtoint::kernel {

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }
inline int r4(int n) noexcept { return (n + 3) & ~3; }

// ---- 4-wide tiles on top of math/simd.hpp ---------------------------------------------------------
#if GTOINT_SIMD_WIDTH <= 4
constexpr int kNV = 4 / simd::width;
struct T4 {
  simd::vd v[kNV];
};
GTOINT_SIMD_INLINE T4 t4_load(const double* p) noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::load(p + i * simd::width);
  return r;
}
GTOINT_SIMD_INLINE void t4_store(double* p, const T4& x) noexcept {
  for (int i = 0; i < kNV; ++i) simd::store(p + i * simd::width, x.v[i]);
}
GTOINT_SIMD_INLINE T4 t4_zero() noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::set1(0.0);
  return r;
}
GTOINT_SIMD_INLINE void t4_fma(double a, const T4& b, T4& c) noexcept {
  const simd::vd va = simd::set1(a);
  for (int i = 0; i < kNV; ++i) c.v[i] = simd::fmadd(va, b.v[i], c.v[i]);
}
#else  // forced width 8: plain 4-wide arrays
struct T4 {
  double v[4];
};
inline T4 t4_load(const double* p) noexcept {
  T4 r;
  std::memcpy(r.v, p, sizeof r.v);
  return r;
}
inline void t4_store(double* p, const T4& x) noexcept { std::memcpy(p, x.v, sizeof x.v); }
inline T4 t4_zero() noexcept { return T4{{0.0, 0.0, 0.0, 0.0}}; }
inline void t4_fma(double a, const T4& b, T4& c) noexcept {
  for (int i = 0; i < 4; ++i) c.v[i] += a * b.v[i];
}
#endif

// C[i][j] = sum_{k < K} A[k*lda + i] B[k*ldb + j],  i < M, j < N (N % 4 == 0)   (C OVERWRITTEN)
template <int CW, int RW>
void gemm_tile(int K, const double* __restrict A, std::size_t lda, const double* __restrict B, std::size_t ldb,
               double* __restrict C, std::size_t ldc) noexcept {
  T4 c[CW][RW];
  for (int x = 0; x < CW; ++x)
    for (int r = 0; r < RW; ++r) c[x][r] = t4_zero();
  for (int k = 0; k < K; ++k) {
    T4 b[RW];
    for (int r = 0; r < RW; ++r) b[r] = t4_load(B + sz(k) * ldb + 4 * sz(r));
    const double* __restrict a = A + sz(k) * lda;
    for (int x = 0; x < CW; ++x)
      for (int r = 0; r < RW; ++r) t4_fma(a[x], b[r], c[x][r]);
  }
  for (int x = 0; x < CW; ++x)
    for (int r = 0; r < RW; ++r) t4_store(C + sz(x) * ldc + 4 * sz(r), c[x][r]);
}

template <int CW>
void gemm_rows(int N, int K, const double* A, std::size_t lda, const double* B, std::size_t ldb, double* C,
               std::size_t ldc) noexcept {
  int j0 = 0;
  for (; j0 + 8 <= N; j0 += 8) gemm_tile<CW, 2>(K, A, lda, B + j0, ldb, C + j0, ldc);
  if (j0 < N) gemm_tile<CW, 1>(K, A, lda, B + j0, ldb, C + j0, ldc);
}

void gemm_at_b(int M, int N, int K, const double* A, std::size_t lda, const double* B, std::size_t ldb, double* C,
               std::size_t ldc) noexcept {
  int i0 = 0;
  for (; i0 + 4 <= M; i0 += 4) gemm_rows<4>(N, K, A + i0, lda, B, ldb, C + sz(i0) * ldc, ldc);
  switch (M - i0) {
    case 3: gemm_rows<3>(N, K, A + i0, lda, B, ldb, C + sz(i0) * ldc, ldc); break;
    case 2: gemm_rows<2>(N, K, A + i0, lda, B, ldb, C + sz(i0) * ldc, ldc); break;
    case 1: gemm_rows<1>(N, K, A + i0, lda, B, ldb, C + sz(i0) * ldc, ldc); break;
    default: break;
  }
}

// ---- gather plans ---------------------------------------------------------------------------------
// For a bra Hermite range box(Lb) and a ket (lc, ang): for every degree group g of ket_table(lc, ang)
// (all j, table order) and every bra index h = (t,u,v) in box(Lb) order:
//     idx[g*nhb + h] = herm_index(t + hx_g, u + hy_g, v + hz_g)       (rows of the batch R tables)
struct Plan3 {
  int nhb = 0;
  int ngroups = 0;
  std::vector<int> idx;
  std::vector<int> gj;     // degree group index j of every group
  std::vector<int> gbeg;   // entries [gbeg, gend) of the ket table
  std::vector<int> gend;
};

constexpr int kPlanMaxLb = 20;
std::atomic<const Plan3*> g_plans[2][11][kPlanMaxLb + 1];
std::mutex g_plan_mutex;

const Plan3& plan3(Angular ang, int lc, int Lb) {
  const int a = ang == Angular::Spherical ? 1 : 0;
  std::atomic<const Plan3*>& slot = g_plans[a][lc][Lb];
  const Plan3* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<Plan3>> storage;  // owns the plans (guarded by the mutex)
  storage.push_back(std::make_unique<Plan3>());
  Plan3* np = storage.back().get();
  const KetTable& kt = ket_table(lc, ang);
  np->nhb = md::nherm(Lb);
  for (int j = 0; j < 6; ++j)
    for (int gi = 0; gi < kt.ngroups[j]; ++gi) {
      const KetTable::Group& G = kt.groups[j][gi];
      for (int t = 0; t <= Lb; ++t)
        for (int u = 0; u <= Lb - t; ++u)
          for (int v = 0; v <= Lb - t - u; ++v) np->idx.push_back(md::herm_index(t + G.hx, u + G.hy, v + G.hz));
      np->gj.push_back(j);
      np->gbeg.push_back(G.begin);
      np->gend.push_back(G.end);
      ++np->ngroups;
    }
  slot.store(np, std::memory_order_release);
  return *np;
}

// Can shell c go through the batched scheme? (segmented; contracted shells only with one degree group)
inline bool batchable(const ShellPairData& c) noexcept {
  return c.one_centre && c.ncontr_a == 1 && c.nprim >= 1 && (c.nj == 1 || c.nprim == 1);
}

// ---- one chunk of auxiliary shells with the same angular momentum ------------------------------------
struct ChunkCtx {
  const ShellPairData* ab;
  const ShellPairData* const* cs;  // all shells of the call
  const std::size_t* col_off;
  std::size_t ldo;
  double omega;
  double* out;
};

void run_chunk(const ChunkCtx& cx, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const ShellPairData& c0 = *cx.cs[shells[0]];
  const Angular ang = c0.ang;
  const int Lb = ab.L, L0 = Lb + lc;
  const int npp = ab.nprim, nhb = ab.nherm, nh0 = md::nherm(L0);
  const int nrows = ab.nrows, nrp = ab.nrows_pad;
  const int nf = c0.nfa;
  const int nj = c0.nj;
  const double sign = (lc & 1) ? -1.0 : 1.0;
  int S = 0;
  bool contracted = false;
  for (int i = 0; i < nI; ++i) {
    const int K = cx.cs[shells[i]]->nprim;
    S += K;
    contracted = contracted || K > 1;
  }
  const int nl = npp * S;
  const std::size_t ldr = r8(sz(nl));
  const int ncolp = nf * nI;
  const int ldw = r4(ncolp);
  const int ktot = npp * nhb;
  const std::size_t ldrs = contracted ? r8(sz(npp) * sz(nI)) : ldr;

  Workspace::Scope scope(ws);
  const std::size_t n_lane = 5 * ldr, n_R = sz(nh0) * ldr, n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L0), md::hermite_r_batch_scaled_scratch(L0, sz(nl))));
  const std::size_t n_Rs = contracted ? sz(nh0) * ldrs : 0;
  const std::size_t n_q = nj > 1 ? r8(sz(nj) * sz(nI)) : 0;
  const std::size_t n_W = r8(sz(ktot) * sz(ldw)), n_C = r8(sz(nrows) * sz(ldw));
  const std::size_t n_slot = r8(5 * sz(S));
  double* base = ws.alloc(n_lane + n_R + n_scr + n_Rs + n_q + n_W + n_C + n_slot);
  double* alpha = base;
  double* PCx = alpha + ldr;
  double* PCy = PCx + ldr;
  double* PCz = PCy + ldr;
  double* scale = PCz + ldr;
  double* R = base + n_lane;
  double* scratch = R + n_R;
  double* Rs = contracted ? scratch + n_scr : R;
  double* qp = scratch + n_scr + n_Rs;  // qp[j*nI + i] = q_i^j (cartesian, K = 1)
  double* W = qp + n_q;
  double* C = W + n_W;

  // ---- lanes ----
  {
    // auxiliary primitive slots (SoA)
    double* __restrict sq = C + n_C;
    double* __restrict scx = sq + S;
    double* __restrict scy = scx + S;
    double* __restrict scz = scy + S;
    double* __restrict swq = scz + S;
    int s = 0;
    for (int i = 0; i < nI; ++i) {
      const ShellPairData& c = *cx.cs[shells[i]];
      const int K = c.nprim;
      for (int kk = 0; kk < K; ++kk, ++s) {
        sq[s] = c.p[kk];
        scx[s] = c.A[0];
        scy[s] = c.A[1];
        scz[s] = c.A[2];
        swq[s] = c.wj[kk] / c.p[kk];
      }
    }
    for (int k = 0; k < npp; ++k) {
      const double p = ab.p[k], Px = ab.Px[k], Py = ab.Py[k], Pz = ab.Pz[k];
      const double pre = sign * kTwoPi52 / p;
      double* __restrict al = alpha + sz(k) * sz(S);
      double* __restrict px = PCx + sz(k) * sz(S);
      double* __restrict py = PCy + sz(k) * sz(S);
      double* __restrict pz = PCz + sz(k) * sz(S);
      double* __restrict sc = scale + sz(k) * sz(S);
      for (int j = 0; j < S; ++j) {
        const double q = sq[j];
        const double t = 1.0 / (p + q);
        al[j] = p * q * t;
        px[j] = Px - scx[j];
        py[j] = Py - scy[j];
        pz[j] = Pz - scz[j];
        sc[j] = pre * swq[j] * std::sqrt(t);
      }
    }
  }
  if (cx.omega == 0.0) {
    for (std::size_t s = sz(nl); s < ldr; ++s) {  // padding lanes
      alpha[s] = 1.0;
      PCx[s] = PCy[s] = PCz[s] = scale[s] = 0.0;
    }
    md::hermite_r_batch_scaled(L0, sz(nl), alpha, PCx, PCy, PCz, scale, R, ldr, scratch);
  } else {
    md::hermite_r_batch(L0, sz(nl), alpha, PCx, PCy, PCz, cx.omega, R, ldr, scratch);
    for (int h = 0; h < nh0; ++h) {
      double* __restrict r = R + sz(h) * ldr;
      const double* __restrict sc = scale;
      for (int s = 0; s < nl; ++s) r[s] *= sc[s];
    }
  }
  if (contracted) {  // Rs[h][k*nI + i] = sum over the primitives of shell i
    for (int h = 0; h < nh0; ++h) {
      const double* __restrict r = R + sz(h) * ldr;
      double* __restrict d = Rs + sz(h) * ldrs;
      int s = 0;
      for (int k = 0; k < npp; ++k)
        for (int i = 0; i < nI; ++i) {
          const int K = cx.cs[shells[i]]->nprim;
          double acc = r[s++];
          for (int kk = 1; kk < K; ++kk) acc += r[s++];
          d[k * nI + i] = acc;
        }
    }
  }
  if (nj > 1)
    for (int i = 0; i < nI; ++i) {
      const double q = cx.cs[shells[i]]->p[0];
      double v = 1.0;
      for (int j = 0; j < nj; ++j, v *= q) qp[j * nI + i] = v;
    }

  // ---- ket step: W[(k*nhb + h)*ldw + f*nI + i] ----
  const Plan3& plan = plan3(ang, lc, Lb);
  const KetTable& kt = ket_table(lc, ang);
  const int* __restrict idx_all = plan.idx.data();
  const double* __restrict kv = kt.val;
  const int* __restrict kf = kt.f;
  const int ng = plan.ngroups;
  for (int k = 0; k < npp; ++k) {
    double* Wk = W + sz(k) * sz(nhb) * sz(ldw);
    const std::size_t roff = sz(k) * sz(nI);
    if (lc == 0) {
      const double val = kv[0];
      for (int h = 0; h < nhb; ++h) {
        const double* __restrict r = Rs + sz(idx_all[h]) * ldrs + roff;
        double* __restrict d = Wk + sz(h) * sz(ldw);
        for (int i = 0; i < nI; ++i) d[i] = val * r[i];
        for (int i = nI; i < ldw; ++i) d[i] = 0.0;
      }
      continue;
    }
    std::memset(Wk, 0, sz(nhb) * sz(ldw) * sizeof(double));
    for (int g = 0; g < ng; ++g) {
      const int* __restrict idx = idx_all + sz(g) * sz(nhb);
      const int j = plan.gj[sz(g)], gb = plan.gbeg[sz(g)], ge = plan.gend[sz(g)];
      const double* __restrict qj = qp + sz(j) * sz(nI);
      for (int h = 0; h < nhb; ++h) {
        const double* __restrict r = Rs + sz(idx[h]) * ldrs + roff;
        double* __restrict wrow = Wk + sz(h) * sz(ldw);
        if (j == 0) {
          for (int e = gb; e < ge; ++e) {
            const double val = kv[e];
            double* __restrict d = wrow + sz(kf[e]) * sz(nI);
            for (int i = 0; i < nI; ++i) d[i] += val * r[i];
          }
        } else {
          for (int e = gb; e < ge; ++e) {
            const double val = kv[e];
            double* __restrict d = wrow + sz(kf[e]) * sz(nI);
            for (int i = 0; i < nI; ++i) d[i] += val * (qj[i] * r[i]);
          }
        }
      }
    }
  }
  // ---- one product for the chunk: C[row][col'] = sum_{k,h} E[k][h][row] W[k][h][col'] ----
  gemm_at_b(nrows, ldw, ktot, ab.E, sz(nrp), W, sz(ldw), C, sz(ldw));
  // ---- scatter into the caller's layout ----
  for (int i = 0; i < nI; ++i) {
    double* __restrict o = cx.out + cx.col_off[shells[i]];
    for (int r = 0; r < nrows; ++r) {
      const double* __restrict cr = C + sz(r) * sz(ldw) + sz(i);
      double* __restrict orow = o + sz(r) * cx.ldo;
      for (int f = 0; f < nf; ++f) orow[f] = cr[sz(f) * sz(nI)];
    }
  }
}

}  // namespace

void coulomb_3c(const ShellPairData& ab, std::span<const ShellPairData* const> cs, const std::size_t* col_off,
                std::size_t ldo, double omega, Workspace& ws, double* out) {
  const int n = static_cast<int>(cs.size());
  if (n == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("gtoint::kernel::coulomb_3c: expects a two-centre pair and one-centre shells");
  const int nrows = ab.nrows;
  auto zero_block = [&](int i) {
    const int nc = cs[sz(i)]->ncontr_a * cs[sz(i)]->nfa;
    for (int r = 0; r < nrows; ++r) std::memset(out + col_off[i] + sz(r) * ldo, 0, sz(nc) * sizeof(double));
  };
  Workspace::Scope scope(ws);
  // shells grouped by angular momentum (batchable ones); the rest one by one
  int* list = reinterpret_cast<int*>(ws.alloc((sz(n) + 1) / 2 + 1));
  int cnt[11] = {};
  for (int i = 0; i < n; ++i) {
    const ShellPairData& c = *cs[sz(i)];
    if (!c.one_centre)
      throw std::invalid_argument("gtoint::kernel::coulomb_3c: expects a two-centre pair and one-centre shells");
    if (c.ang != ab.ang) throw std::invalid_argument("gtoint::kernel: pair data built for different Angular types");
    if (ab.nprim == 0 || c.nprim == 0) {
      zero_block(i);
    } else if (batchable(c)) {
      ++cnt[c.la];
    } else {
      // single-shell kernel into a temporary block, then strided copy
      Workspace::Scope s2(ws);
      const int nc = c.ncontr_a * c.nfa;
      double* blk = ws.alloc(sz(nrows) * sz(nc));
      coulomb_3c(ab, c, omega, ws, blk);
      for (int r = 0; r < nrows; ++r)
        std::memcpy(out + col_off[i] + sz(r) * ldo, blk + sz(r) * sz(nc), sz(nc) * sizeof(double));
    }
  }
  if (ab.nprim == 0) return;
  int start[12];
  start[0] = 0;
  for (int l = 0; l <= 10; ++l) start[l + 1] = start[l] + cnt[l];
  {
    int fill[11];
    for (int l = 0; l <= 10; ++l) fill[l] = start[l];
    for (int i = 0; i < n; ++i) {
      const ShellPairData& c = *cs[sz(i)];
      if (c.nprim > 0 && batchable(c)) list[fill[c.la]++] = i;
    }
  }
  const ChunkCtx cx{&ab, cs.data(), col_off, ldo, omega, out};
  const int npp = ab.nprim, nhb = ab.nherm;
  for (int lc = 0; lc <= 10; ++lc) {
    if (cnt[lc] == 0) continue;
    const int L0 = ab.L + lc;
    const int nh0 = md::nherm(L0);
    const int nf = cs[sz(list[start[lc]])]->nfa;
    // chunk size: R tables (nh0 x lanes) and W (npp*nhb x nf*nI) within soft budgets
    constexpr std::size_t kRBudget = 24576, kWBudget = 32768;
    int i = start[lc];
    const int e = start[lc + 1];
    while (i < e) {
      int nI = 0, S = 0;
      while (i + nI < e) {
        const int K = cs[sz(list[i + nI])]->nprim;
        const std::size_t lanes = sz(npp) * sz(S + K);
        const std::size_t wsz = sz(npp) * sz(nhb) * sz(nf) * sz(nI + 1);
        if (nI > 0 && (lanes * sz(nh0) > kRBudget || wsz > kWBudget || lanes > 512)) break;
        S += K;
        ++nI;
      }
      run_chunk(cx, lc, list + i, nI, ws);
      i += nI;
    }
  }
}

}  // namespace gtoint::kernel
