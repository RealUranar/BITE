// Batched three-centre Coulomb kernel (ab|c_i) for ONE bra pair and a LIST of auxiliary shells
// (kernels.hpp: coulomb_3c(const ShellPairData&, std::span<const ShellPairData* const>, ...)).
//
// Same formulas as coulomb_2c3c.cpp (McMurchie-Davidson, solid-harmonic Hermite kets):
//   (ab|c) = sum_{k in ab, k' in c} 2 pi^(5/2) / (p q sqrt(p+q))
//              sum_{h, h'} E_ab[k][h][row] (-1)^{lc} Int_j[f][h'] wj[j][k'] R_{h+h'}(alpha, P_k - C)
// but organised across auxiliary shells instead of per shell:
//   * auxiliary shells are grouped by angular momentum; a group is processed in chunks of nI shells.
//   * lanes = (bra primitive pair k, auxiliary primitive s), lane = k*S + s (S = primitives of the
//     chunk). R_{tuv}(alpha_lane, P_k - C_s) for all lanes with md::hermite_r_batch[_scaled] (SIMD across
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
//
// The same file holds the J-engine entry points (kernels.hpp: hermite_density, coulomb_3c_jdens,
// coulomb_3c_jpot, hermite_apply). They share the lane / R-table set-up (lane_tables, on the raw lanes
// k*S + s) but replace the ket step and the dense product by one contraction of the R tables with the
// pair's Hermite density (or of the coefficient-folded kets for the Hermite potential), accumulated over
// the bra primitive pairs in registers (see "J-engine chunks" below).
// Note: hot loops keep bounds in locals and use __restrict (clang-cl compiles with -fno-strict-aliasing).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::kernel {

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }
inline int r4(int n) noexcept { return (n + 3) & ~3; }

// ---- 4-wide tiles on top of math/simd.hpp ---------------------------------------------------------
#if BITE_SIMD_WIDTH <= 4
constexpr int kNV = 4 / simd::width;
struct T4 {
  simd::vd v[kNV];
};
BITE_SIMD_INLINE T4 t4_load(const double* p) noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::load(p + i * simd::width);
  return r;
}
BITE_SIMD_INLINE void t4_store(double* p, const T4& x) noexcept {
  for (int i = 0; i < kNV; ++i) simd::store(p + i * simd::width, x.v[i]);
}
BITE_SIMD_INLINE T4 t4_zero() noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::set1(0.0);
  return r;
}
BITE_SIMD_INLINE void t4_fma(double a, const T4& b, T4& c) noexcept {
  const simd::vd va = simd::set1(a);
  for (int i = 0; i < kNV; ++i) c.v[i] = simd::fmadd(va, b.v[i], c.v[i]);
}
BITE_SIMD_INLINE void t4_fmav(const T4& a, const T4& b, T4& c) noexcept {
  for (int i = 0; i < kNV; ++i) c.v[i] = simd::fmadd(a.v[i], b.v[i], c.v[i]);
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
inline void t4_fmav(const T4& a, const T4& b, T4& c) noexcept {
  for (int i = 0; i < 4; ++i) c.v[i] += a.v[i] * b.v[i];
}
#endif

// C[i][j] = sum_{k < K} A[k*lda + i] B[k*ldb + j],  i < M, j < N (N % 4 == 0)   (C OVERWRITTEN)
template <int CW, int RW>
void gemm_tile(int K, const double* __restrict A, std::size_t lda, const double* __restrict B, std::size_t ldb,
               double* __restrict C, std::size_t ldc) noexcept {
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) c[x][r] = t4_zero();
  for (int k = 0; k < K; ++k) {
    T4 b[RW];
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) b[r] = t4_load(B + sz(k) * ldb + 4 * sz(r));
    const double* __restrict a = A + sz(k) * lda;
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
      BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) t4_fma(a[x], b[r], c[x][r]);
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) t4_store(C + sz(x) * ldc + 4 * sz(r), c[x][r]);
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
// J-engine chunk budgets (doubles of the R table / contraction work, lanes)
constexpr std::size_t kJRBudget = 32768, kJMaxLanes = 1024;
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

// ---- auxiliary shells of a chunk -------------------------------------------------------------------
// Primitive slots s < S of the chunk's shells (shell i owns [so[i], so[i+1])) as SoA arrays, readable up to
// r8(S) (finite values past S), plus p[0] and the output offset of every shell (col: J-engine only).
struct AuxChunk {
  int nI = 0, S = 0, nj = 1;
  bool contracted = false;  ///< some shell has K > 1
  const int* so = nullptr;
  const double *q = nullptr, *cx = nullptr, *cy = nullptr, *cz = nullptr, *wq = nullptr;
  const double* q0 = nullptr;
  const std::size_t* col = nullptr;
};

// one slot of primitive kk of shell c (the same expressions wherever slots are filled)
inline void put_slot(const ShellPairData& c, int kk, std::size_t s, double* q, double* cx, double* cy, double* cz,
                     double* wq) noexcept {
  q[s] = c.p[kk];
  cx[s] = c.A[0];
  cy[s] = c.A[1];
  cz[s] = c.A[2];
  wq[s] = c.wq ? c.wq[kk] : c.wj[kk] / c.p[kk];  // wq: the same quotient, computed once per shell
}
inline void pad_slots(std::size_t s0, std::size_t s1, double* q, double* cx, double* cy, double* cz, double* wq) noexcept {
  for (std::size_t s = s0; s < s1; ++s) {  // slot padding (harmless finite values)
    q[s] = 1.0;
    cx[s] = cy[s] = cz[s] = wq[s] = 0.0;
  }
}

// chunk of the shells cs[shells[0..nI)] (all batchable), slots gathered into ws (caller's scope)
AuxChunk gather_chunk(const ShellPairData* const* cs, const int* shells, int nI, Workspace& ws) {
  AuxChunk ch;
  ch.nI = nI;
  ch.nj = cs[shells[0]]->nj;
  int* so = reinterpret_cast<int*>(ws.alloc(sz(nI) / 2 + 1));
  so[0] = 0;
  int S = 0;
  for (int i = 0; i < nI; ++i) {
    const int K = cs[shells[i]]->nprim;
    S += K;
    so[i + 1] = S;
    ch.contracted = ch.contracted || K > 1;
  }
  const std::size_t S8 = r8(sz(S));
  double* q = ws.alloc(5 * S8 + r8(sz(nI)));
  double *cx = q + S8, *cy = cx + S8, *cz = cy + S8, *wq = cz + S8, *q0 = wq + S8;
  std::size_t s = 0;
  for (int i = 0; i < nI; ++i) {
    const ShellPairData& c = *cs[shells[i]];
    for (int kk = 0; kk < c.nprim; ++kk, ++s) put_slot(c, kk, s, q, cx, cy, cz, wq);
    q0[i] = c.p[0];
  }
  pad_slots(s, S8, q, cx, cy, cz, wq);
  ch.S = S;
  ch.so = so;
  ch.q = q, ch.cx = cx, ch.cy = cy, ch.cz = cz, ch.wq = wq, ch.q0 = q0;
  return ch;
}

// J-engine auxiliary shells: a JAuxSet or the same tables of one call's list in the workspace
struct JAuxView {
  const ShellPairData* const* cs = nullptr;
  const std::size_t* col = nullptr;
  const int *l = nullptr, *kind = nullptr, *so = nullptr;
  const double *q = nullptr, *cx = nullptr, *cy = nullptr, *cz = nullptr, *wq = nullptr, *q0 = nullptr;
};

inline int jkind(const ShellPairData& c) noexcept { return c.nprim == 0 ? 0 : batchable(c) ? 1 : 2; }

// per-shell and slot tables of shells cs[0..n) (so has n + 1 entries, slot arrays so[n] + 8)
void fill_jaux(const ShellPairData* const* cs, std::size_t n, int* l, int* kind, int* so, double* q0, double* q,
               double* cx, double* cy, double* cz, double* wq) {
  std::size_t s = 0;
  for (std::size_t t = 0; t < n; ++t) {
    const ShellPairData& c = *cs[t];
    l[t] = c.la;
    kind[t] = jkind(c);
    so[t] = static_cast<int>(s);
    q0[t] = c.nprim > 0 ? c.p[0] : 1.0;
    if (kind[t] == 1)
      for (int kk = 0; kk < c.nprim; ++kk, ++s) put_slot(c, kk, s, q, cx, cy, cz, wq);
  }
  so[n] = static_cast<int>(s);
  pad_slots(s, s + 8, q, cx, cy, cz, wq);
}

std::size_t count_jslots(const ShellPairData* const* cs, std::size_t n) {
  std::size_t S = 0;
  for (std::size_t t = 0; t < n; ++t)
    if (jkind(*cs[t]) == 1) S += sz(cs[t]->nprim);
  return S;
}

// chunk of the view's shells shells[0..nI) (batched): a run of consecutive shells points into the view's
// arrays, any other selection is gathered into ws (caller's scope)
AuxChunk view_chunk(const JAuxView& v, const int* shells, int nI, Workspace& ws) {
  AuxChunk ch;
  ch.nI = nI;
  ch.nj = v.cs[shells[0]]->nj;
  int* so = reinterpret_cast<int*>(ws.alloc(sz(nI) / 2 + 1));
  const int t0 = shells[0];
  bool run = true;
  int S = 0;
  so[0] = 0;
  for (int i = 0; i < nI; ++i) {
    const int t = shells[i];
    const int K = v.so[t + 1] - v.so[t];
    S += K;
    so[i + 1] = S;
    ch.contracted = ch.contracted || K > 1;
    run = run && t == t0 + i;
  }
  ch.S = S;
  ch.so = so;
  if (run) {
    const std::size_t b = sz(v.so[t0]);
    ch.q = v.q + b, ch.cx = v.cx + b, ch.cy = v.cy + b, ch.cz = v.cz + b, ch.wq = v.wq + b;
    ch.q0 = v.q0 + t0;
    ch.col = v.col + t0;
    return ch;
  }
  const std::size_t S8 = r8(sz(S)), n8 = r8(sz(nI));
  double* q = ws.alloc(5 * S8 + 2 * n8);
  double *cx = q + S8, *cy = cx + S8, *cz = cy + S8, *wq = cz + S8, *q0 = wq + S8;
  std::size_t* col = reinterpret_cast<std::size_t*>(q0 + n8);
  for (int i = 0; i < nI; ++i) {
    const int t = shells[i];
    const std::size_t b = sz(v.so[t]), K = sz(v.so[t + 1]) - b, d = sz(so[i]);
    for (std::size_t k = 0; k < K; ++k) {
      q[d + k] = v.q[b + k];
      cx[d + k] = v.cx[b + k];
      cy[d + k] = v.cy[b + k];
      cz[d + k] = v.cz[b + k];
      wq[d + k] = v.wq[b + k];
    }
    q0[i] = v.q0[t];
    col[i] = v.col[t];
  }
  pad_slots(sz(S), S8, q, cx, cy, cz, wq);
  ch.q = q, ch.cx = cx, ch.cy = cy, ch.cz = cz, ch.wq = wq, ch.q0 = q0, ch.col = col;
  return ch;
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

// R tables of one chunk (AuxChunk: nI auxiliary shells of angular momentum lc, all batchable), allocated
// in ws (caller's scope). Lanes (k, s): bra primitive pair k, auxiliary primitive slot s < S (the primitives
// of shell i are the slots [so[i], so[i+1])):
//   reduce = false: Rs[h*ldrs + k*S + s] = scale(k,s) R_h(alpha_ks, P_k - C_s)
//   reduce = true:  Rs[h*ldrs + k*nI + i] = sum over the slots s of shell i (equal to the above if all K = 1)
// h < nherm(Lb + lc), scale = (-1)^lc 2 pi^(5/2) wj / (p q sqrt(p+q)). Lanes beyond the used ones up to ldrs
// are zero. qp[j*nI + i] = q_i^j (only for nj > 1, K = 1).
struct LaneTables {
  const double* Rs = nullptr;
  std::size_t ldrs = 0;
  const double* qp = nullptr;
  int S = 0;
  const int* so = nullptr;  ///< slot offsets so[0..nI]
  const double *PCx = nullptr, *PCy = nullptr, *PCz = nullptr;  ///< P_k - C_s per raw lane (finite up to ldrs)
};

// m0 > 0 (omega = 0, reduce = false only): rows h < nherm(L0 - m0) of stage m0, scale R^{(m0)}_h (J-engine with
// spherical kets, see jdens_hobson)
LaneTables lane_tables(const ShellPairData& ab, const AuxChunk& ch, int lc, double omega, Workspace& ws,
                       bool reduce = true, int m0 = 0) {
  const int Lb = ab.L, L0 = Lb + lc;
  const int npp = ab.nprim, nh0 = md::nherm(L0 - m0);
  const int nj = ch.nj, nI = ch.nI, S = ch.S;
  const int* so = ch.so;
  const double sign = (lc & 1) ? -1.0 : 1.0;
  const bool contracted = ch.contracted && reduce;
  const int nl = npp * S;
  // raw lanes (reduce = false): 8 slots readable from any k, i.e. up to lane (npp-1)*S + r8(S) - 1
  const std::size_t ldr = reduce ? r8(sz(nl)) : r8(sz(nl) + 7);
  const std::size_t ldrs = contracted ? r8(sz(npp) * sz(nI)) : ldr;
  // lane arrays: stride ldr + 8 (the vectorised setup below writes up to 7 lanes past the last one)
  const std::size_t ldl = ldr + 8, n_lane = 5 * ldl, n_R = sz(nh0) * ldr,
                    n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L0), md::hermite_r_batch_scaled_sorted_scratch(L0, sz(nl))));
  const std::size_t n_Rs = contracted ? sz(nh0) * ldrs : 0;
  const std::size_t n_q = nj > 1 ? r8(sz(nj) * sz(nI)) : 0;
  double* base = ws.alloc(n_lane + n_R + n_scr + n_Rs + n_q);
  double* alpha = base;
  double* PCx = alpha + ldl;
  double* PCy = PCx + ldl;
  double* PCz = PCy + ldl;
  double* scale = PCz + ldl;
  double* R = base + n_lane;
  double* scratch = R + n_R;
  double* Rs = contracted ? scratch + n_scr : R;
  double* qp = scratch + n_scr + n_Rs;  // qp[j*nI + i] = q_i^j (cartesian, K = 1)

  // ---- lanes ----
  {
    // auxiliary primitive slots (SoA, AuxChunk: readable up to r8(S))
    const double* __restrict sq = ch.q;
    const double* __restrict scx = ch.cx;
    const double* __restrict scy = ch.cy;
    const double* __restrict scz = ch.cz;
    const double* __restrict swq = ch.wq;
    // per lane: t = 1/(p+q), alpha = p q t, PC = P - C, scale = pre (wj/q) sqrt(t); whole SIMD vectors per
    // bra primitive pair (the tail spills into the next pair's lanes, which are written afterwards, or into
    // the padding); same operation sequence as the scalar form
    using simd::vd;
    constexpr int W = simd::width;
    const vd one = simd::set1(1.0);
    for (int k = 0; k < npp; ++k) {
      const vd p = simd::set1(ab.p[k]), Px = simd::set1(ab.Px[k]), Py = simd::set1(ab.Py[k]), Pz = simd::set1(ab.Pz[k]);
      const vd pre = simd::set1(sign * kTwoPi52 / ab.p[k]);
      const std::size_t o = sz(k) * sz(S);
      for (int j = 0; j < S; j += W) {
        const vd q = simd::load(sq + j);
        const vd t = one / (p + q);
        simd::store(alpha + o + sz(j), p * q * t);
        simd::store(PCx + o + sz(j), Px - simd::load(scx + j));
        simd::store(PCy + o + sz(j), Py - simd::load(scy + j));
        simd::store(PCz + o + sz(j), Pz - simd::load(scz + j));
        simd::store(scale + o + sz(j), pre * simd::load(swq + j) * simd::sqrt(t));
      }
    }
  }
  if (omega == 0.0) {
    for (std::size_t s = sz(nl); s < ldr; ++s) {  // padding lanes
      alpha[s] = 1.0;
      PCx[s] = PCy[s] = PCz[s] = scale[s] = 0.0;
    }
    // lanes of one bra pair against many auxiliary centres mix the two Boys branches in nearly every vector
    // group: the sorted variant evaluates each lane in its own branch only (bit-identical R)
    if (m0 > 0)
      md::hermite_r_batch_scaled_sorted_m0(L0 - m0, m0, sz(nl), alpha, PCx, PCy, PCz, scale, R, ldr, scratch);
    else
      md::hermite_r_batch_scaled_sorted(L0, sz(nl), alpha, PCx, PCy, PCz, scale, R, ldr, scratch);
    // the batch writes lanes only up to nl rounded to simd::width (the lanes from nl on as zeros: scale 0), so
    // the lanes from there up to ldr keep stale workspace contents; consumers read 8 lanes at a time and multiply
    // the padding by 0, which turns inf/NaN left in the workspace into NaN (issue #34). Zero them in every row.
    {
      using simd::vd;
      constexpr std::size_t W = static_cast<std::size_t>(simd::width);
      const std::size_t nw = (sz(nl) + W - 1) / W * W;  // ldr and nw are multiples of W
      const vd zero = simd::set1(0.0);
      for (int h = 0; h < nh0; ++h)
        for (std::size_t s = nw; s < ldr; s += W) simd::store(R + sz(h) * ldr + s, zero);
    }
  } else {
    md::hermite_r_batch(L0, sz(nl), alpha, PCx, PCy, PCz, omega, R, ldr, scratch);
    for (int h = 0; h < nh0; ++h) {
      double* __restrict r = R + sz(h) * ldr;
      const double* __restrict sc = scale;
      for (int s = 0; s < nl; ++s) r[s] *= sc[s];
      for (std::size_t s = sz(nl); s < ldr; ++s) r[s] = 0.0;
    }
  }
  if (contracted) {  // Rs
    const std::size_t used = sz(npp) * sz(nI);
    const int* __restrict o = so;
    for (int h = 0; h < nh0; ++h) {
      const double* __restrict r = R + sz(h) * ldr;
      double* __restrict d = Rs + sz(h) * ldrs;
      for (int k = 0; k < npp; ++k) {
        const double* __restrict rk = r + sz(k) * sz(S);
        double* __restrict dk = d + sz(k) * sz(nI);
        for (int i = 0; i < nI; ++i) {
          double acc = rk[o[i]];
          for (int s = o[i] + 1; s < o[i + 1]; ++s) acc += rk[s];
          dk[i] = acc;
        }
      }
      for (std::size_t m = used; m < ldrs; ++m) d[m] = 0.0;
    }
  }
  if (nj > 1)
    for (int i = 0; i < nI; ++i) {
      const double q = ch.q0[i];
      double v = 1.0;
      for (int j = 0; j < nj; ++j, v *= q) qp[j * nI + i] = v;
    }
  return LaneTables{Rs, ldrs, qp, S, so, PCx, PCy, PCz};
}

void run_chunk(const ChunkCtx& cx, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const ShellPairData& c0 = *cx.cs[shells[0]];
  const Angular ang = c0.ang;
  const int Lb = ab.L;
  const int npp = ab.nprim, nhb = ab.nherm;
  const int nrows = ab.nrows, nrp = ab.nrows_pad;
  const int nf = c0.nfa;
  const int ncolp = nf * nI;
  const int ldw = r4(ncolp);
  const int ktot = npp * nhb;

  Workspace::Scope scope(ws);
  const LaneTables lt = lane_tables(ab, gather_chunk(cx.cs, shells, nI, ws), lc, cx.omega, ws);
  const double* Rs = lt.Rs;
  const std::size_t ldrs = lt.ldrs;
  const double* qp = lt.qp;
  const std::size_t n_W = r8(sz(ktot) * sz(ldw)), n_C = r8(sz(nrows) * sz(ldw));
  double* W = ws.alloc(n_W + n_C);
  double* C = W + n_W;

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

// =================================================================================================
// J-engine chunks (see kernels.hpp). R tables on the raw lanes k*S + s (bra primitive pair k, auxiliary
// primitive slot s < S; lane_tables(..., reduce = false), rows padded so that 8 slots can be read from
// any k). Both sides accumulate over the bra primitive pairs in registers, 8 slots per step (slots
// s >= S of a step read neighbouring finite lanes and are discarded / multiplied by zero):
//   density side:   u[g][s] = sum_k sum_h Dh[k][h] R[idx[g][h]][k*S + s]        (g tiles of 4)
//                   gamma_i[f] += sum_g Int[f][g] q_i^j(g) sum_{s in i} u[g][s]
//   potential side: Vh[k][h] += sum_s sum_g Cl[g][s] R[idx[g][h]][k*S + s]      (h tiles of 4)
//                   Cl[g][s] = q_i^j(g) sum_f Int[f][g] coef_i[f] (s in shell i; 0 for s >= S)
// =================================================================================================

// U[gg][s0..s0+8) = sum_k sum_h Dh[k*nhb + h] R[idx_gg[h]*ld + k*S + s0 + ..]
template <int GW>
BITE_SIMD_INLINE void jd_tile(int npp, int nhb, int S, const int* const* idx, const double* __restrict Dh,
                                const double* __restrict R, std::size_t ld, double* const* U) noexcept {
  T4 acc[GW][2];
  for (int g = 0; g < GW; ++g) acc[g][0] = acc[g][1] = t4_zero();
  for (int k = 0; k < npp; ++k) {
    const double* __restrict rk = R + sz(k) * sz(S);
    const double* __restrict dk = Dh + sz(k) * sz(nhb);
    for (int h = 0; h < nhb; ++h) {
      const double d = dk[h];
      for (int g = 0; g < GW; ++g) {
        const double* __restrict r = rk + sz(idx[g][h]) * ld;
        t4_fma(d, t4_load(r), acc[g][0]);
        t4_fma(d, t4_load(r + 4), acc[g][1]);
      }
    }
  }
  for (int g = 0; g < GW; ++g) {
    t4_store(U[g], acc[g][0]);
    t4_store(U[g] + 4, acc[g][1]);
  }
}

// out[hh] += sum_{s < 8*nsb} sum_g Cl[g*ldc + s] rk[idx[g*nhb + h0 + hh]*ld + s]   (horizontal sums in fixed order)
template <int HW>
BITE_SIMD_INLINE void jp_tile(int ng, int nsb, int nhb, int h0, const int* __restrict idx, const double* __restrict Cl,
                                std::size_t ldc, const double* __restrict rk, std::size_t ld, double* out) noexcept {
  T4 acc[HW][2];
  for (int h = 0; h < HW; ++h) acc[h][0] = acc[h][1] = t4_zero();
  for (int b = 0; b < nsb; ++b) {
    for (int g = 0; g < ng; ++g) {
      const T4 c0 = t4_load(Cl + sz(g) * ldc + 8 * sz(b)), c1 = t4_load(Cl + sz(g) * ldc + 8 * sz(b) + 4);
      const int* ig = idx + sz(g) * sz(nhb) + sz(h0);
      for (int h = 0; h < HW; ++h) {
        const double* __restrict r = rk + sz(ig[h]) * ld + 8 * sz(b);
        t4_fmav(c0, t4_load(r), acc[h][0]);
        t4_fmav(c1, t4_load(r + 4), acc[h][1]);
      }
    }
  }
  for (int h = 0; h < HW; ++h) {
    double t[8];
    t4_store(t, acc[h][0]);
    t4_store(t + 4, acc[h][1]);
    out[h] += ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
  }
}

// ---- spherical kets: solid-harmonic (Hobson) form of the density side --------------------------------------
// A spherical ket of l = lc expands into Hermite functions of degree lc only: gamma_f = sum_a Int[f][a] U[a], |a| = lc,
// U[a] = sum_h D[h] R_{h+a}, and S_f(y) = sum_a Int[f][a] y^a is a solid harmonic. Hobson's theorem,
// S_f(grad) F(r^2) = 2^lc S_f(x) F^(lc)(r^2), and Leibniz's rule give the same gamma_f from the stage-lc table
// R^{(lc)}_h, |h| <= Lb (binom(Lb+4, 4) recursion entries and Lb + 1 Boys orders instead of binom(L0+4, 4) and L0 + 1):
//   sum_a Int[f][a] U[a] = sum_a Int[f][a] a! Qt[a],   Qt[a] = sum_{h1 <= a, |h1| <= Lb} W[h1] x^(a-h1) / (a-h1)!,
//   W[h1] = sum_{|h2| <= Lb - |h1|} binom(h1 + h2, h1) D[h1 + h2] R^{(lc)}_{h2},   x = P - C.
// (Qt[a] a! differs from U[a] for a single a; only the harmonic combinations agree.) Not bit-identical to the
// full-table path: other operations, the same value within rounding (the terms are of the size of the result).
struct PlanH {
  int nw = 0, nt = 0, nx = 0, na = 0, ng = 0;
  std::vector<int> wbeg, wrow, wbox;  // W[w] = sum_{t in [wbeg[w], wbeg[w+1])} wc[t] D[wbox[t]] R[wrow[t]]
  std::vector<double> wc;
  std::vector<int> xpar, xax, xn;     // X[x] = X[xpar[x]] * P_xax / xn (x = herm_index(b), |b| <= lc)
  std::vector<int> qbeg, qw, qx;      // row r (a of degree lc, herm order): Qt[r] = sum_t W[qw[t]] X[qx[t]]
  std::vector<double> afac;           // a! of row r
  std::vector<int> gmap;              // row of ket-table group gi
  // potential side (jpot_hobson): the W terms grouped by box h = h1 + h2 (Vh index), w in increasing order
  int nb = 0;
  std::vector<int> pbeg, pw, prow;    // Vh[h] += sum_{t in [pbeg[h], pbeg[h+1])} pc[t] sum_s Y[pw[t]] R[prow[t]]
  std::vector<double> pc;
};
std::atomic<const PlanH*> g_planh[11][kPlanMaxLb + 1];

// Where the Hobson form is used (density and potential side alike, so that J and gamma stay transposes of each
// other): spherical kets, lc >= 1, omega = 0, Lb <= 6 and lc <= 6. The form trades the R tables of degree up to
// Lb + lc for binomially weighted sums sum_{h1+h2=h} binom(h, h1) D[h] R^{(lc)}_{h2} x^(a-h1)/(a-h1)! whose terms
// grow with Lb (binom(h, h1) for |h| <= Lb; Leibniz expansion) and with the auxiliary exponent relative to the bra
// (large alpha |x|^2 terms that cancel in the harmonic combination): against the dense (ab|c) kernel the error is
// that of the full table up to Lb = 6, lc <= 6 (both within a factor ~2 over random exponents), up to 8 times
// larger for lc >= 7 and 3-50 times from Lb = 7 on (I61b probes: la = lb = 10, lc = 9, aux on a bra centre 2e-9
// against 6e-12). Bra pairs up to f f and auxiliary shells up to i (def2-universal-jkfit) keep the shortcut.
constexpr int kHobsonMaxLb = 6, kHobsonMaxLc = 6;
constexpr bool hobson_ok(int Lb, int lc) noexcept { return lc >= 1 && lc <= kHobsonMaxLc && Lb <= kHobsonMaxLb; }
static_assert(kHobsonMaxLb <= kPlanMaxLb);

// The same tables at compile time for small Lb, lc (fully unrolled kernel, HobK)
// shortcut: Lb > 3 or lc > 4 run the runtime-table loops (malbacNi/def2-TZVP: 5 % of the lanes, 15 % of the I44
// time); the potential side has the transposed form (jpot_hobson, HobPK) with the same limits
constexpr int kHobMaxLb = 3, kHobMaxLc = 4;
struct HobC {
  int nw = 0, nt = 0, nx = 0, na = 0;
  int wbeg[21] = {}, wrow[128] = {}, wbox[128] = {};
  double wc[128] = {};
  int xpar[36] = {}, xax[36] = {}, xn[36] = {};
  double xinv[36] = {};
  int qbeg[16] = {}, qw[160] = {}, qx[160] = {};
};
constexpr double hob_fact(int n) {
  double f = 1.0;
  for (int i = 2; i <= n; ++i) f *= i;
  return f;
}
constexpr double hob_binom(int n, int k) { return hob_fact(n) / (hob_fact(k) * hob_fact(n - k)); }

// fills the tables (Sink: push-style writer shared by the runtime and the compile-time plans)
template <class Sink>
constexpr void hob_tables(int Lb, int lc, Sink& o) {
  const int Lw = lc < Lb ? lc : Lb;
  for (int n1 = 0; n1 <= Lw; ++n1)  // h1 in increasing herm_index: consecutive term ranges
    for (int t1 = n1; t1 >= 0; --t1)
      for (int u1 = n1 - t1; u1 >= 0; --u1) {
        const int v1 = n1 - t1 - u1;
        o.wstart();
        for (int t2 = 0; t2 <= Lb - n1; ++t2)
          for (int u2 = 0; u2 <= Lb - n1 - t2; ++u2)
            for (int v2 = 0; v2 <= Lb - n1 - t2 - u2; ++v2)
              o.wterm(md::herm_index(t2, u2, v2), md::box_index(Lb, t1 + t2, u1 + u2, v1 + v2),
                      hob_binom(t1 + t2, t1) * hob_binom(u1 + u2, u1) * hob_binom(v1 + v2, v1));
      }
  o.wstart();
  o.xterm(0, 0, 0);
  for (int n = 1; n <= lc; ++n)
    for (int t = n; t >= 0; --t)
      for (int u = n - t; u >= 0; --u) {
        const int v = n - t - u;
        if (t > 0) o.xterm(md::herm_index(t - 1, u, v), 0, t);
        else if (u > 0) o.xterm(md::herm_index(t, u - 1, v), 1, u);
        else o.xterm(md::herm_index(t, u, v - 1), 2, v);
      }
  for (int ax = lc; ax >= 0; --ax)  // rows: a of degree lc in herm order
    for (int ay = lc - ax; ay >= 0; --ay) {
      const int az = lc - ax - ay;
      o.qstart(hob_fact(ax) * hob_fact(ay) * hob_fact(az));
      for (int t1 = 0; t1 <= ax; ++t1)
        for (int u1 = 0; u1 <= ay; ++u1)
          for (int v1 = 0; v1 <= az; ++v1)
            if (t1 + u1 + v1 <= Lw) o.qterm(md::herm_index(t1, u1, v1), md::herm_index(ax - t1, ay - u1, az - v1));
    }
  o.qstart(0.0);
}

struct HobRtSink {
  PlanH* p;
  void wstart() { p->wbeg.push_back(static_cast<int>(p->wrow.size())); }
  void wterm(int r, int b, double c) {
    p->wrow.push_back(r);
    p->wbox.push_back(b);
    p->wc.push_back(c);
  }
  void xterm(int par, int ax, int n) {
    p->xpar.push_back(par);
    p->xax.push_back(ax);
    p->xn.push_back(n);
  }
  void qstart(double af) {
    p->qbeg.push_back(static_cast<int>(p->qw.size()));
    if (af > 0.0) p->afac.push_back(af);
  }
  void qterm(int w, int x) {
    p->qw.push_back(w);
    p->qx.push_back(x);
  }
};
struct HobCtSink {
  HobC* p;
  constexpr void wstart() { p->wbeg[p->nw++] = p->nt; }
  constexpr void wterm(int r, int b, double c) {
    p->wrow[p->nt] = r;
    p->wbox[p->nt] = b;
    p->wc[p->nt++] = c;
  }
  constexpr void xterm(int par, int ax, int n) {
    p->xpar[p->nx] = par;
    p->xax[p->nx] = ax;
    p->xn[p->nx] = n;
    p->xinv[p->nx++] = n > 0 ? 1.0 / n : 1.0;
  }
  int nq = 0;
  constexpr void qstart(double) { p->qbeg[p->na++] = nq; }
  constexpr void qterm(int w, int x) {
    p->qw[nq] = w;
    p->qx[nq++] = x;
  }
};
constexpr HobC hob_build(int Lb, int lc) {
  HobC c;
  HobCtSink o{&c};
  hob_tables(Lb, lc, o);
  c.nw -= 1;  // the closing wstart / qstart
  c.na -= 1;
  return c;
}

// The W terms of a HobC regrouped by box (potential side, see jpot_hobson); boxes 0 .. nb-1, nb = nherm(Lb)
struct HobT {
  int nb = 0;
  int pbeg[21] = {}, pw[128] = {}, prow[128] = {};
  double pc[128] = {};
};
template <class Push>
constexpr int hob_by_box(int nt, int nw, const int* wbeg, const int* wrow, const int* wbox, const double* wc, Push&& push) {
  int nb = 0;
  for (int t = 0; t < nt; ++t) nb = wbox[t] + 1 > nb ? wbox[t] + 1 : nb;
  for (int b = 0; b < nb; ++b)
    for (int w = 0; w < nw; ++w)
      for (int t = wbeg[w]; t < wbeg[w + 1]; ++t)
        if (wbox[t] == b) push(b, w, wrow[t], wc[t]);
  return nb;
}
constexpr HobT hob_transpose(const HobC& h) {
  HobT o;
  int n = 0, last = -1;
  o.nb = hob_by_box(h.nt, h.nw, h.wbeg, h.wrow, h.wbox, h.wc, [&](int b, int w, int r, double c) {
    for (; last < b; ++last) o.pbeg[last + 1] = n;
    o.pw[n] = w;
    o.prow[n] = r;
    o.pc[n++] = c;
  });
  for (; last < o.nb; ++last) o.pbeg[last + 1] = n;
  return o;
}

// nullptr if the ket table of lc has groups of lower degree (not a spherical ket)
const PlanH* planh(int lc, int Lb) {
  std::atomic<const PlanH*>& slot = g_planh[lc][Lb];
  const PlanH* p = slot.load(std::memory_order_acquire);
  if (p) return p->ng < 0 ? nullptr : p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return p->ng < 0 ? nullptr : p;
  static std::vector<std::unique_ptr<PlanH>> storage;  // guarded by the mutex
  storage.push_back(std::make_unique<PlanH>());
  PlanH* np = storage.back().get();
  HobRtSink o{np};
  hob_tables(Lb, lc, o);
  np->nw = static_cast<int>(np->wbeg.size()) - 1;
  np->nt = static_cast<int>(np->wrow.size());
  np->nx = static_cast<int>(np->xpar.size());
  np->na = static_cast<int>(np->afac.size());
  np->nb = hob_by_box(np->nt, np->nw, np->wbeg.data(), np->wrow.data(), np->wbox.data(), np->wc.data(),
                      [&](int b, int w, int r, double c) {
                        while (static_cast<int>(np->pbeg.size()) <= b) np->pbeg.push_back(static_cast<int>(np->pw.size()));
                        np->pw.push_back(w);
                        np->prow.push_back(r);
                        np->pc.push_back(c);
                      });
  np->pbeg.push_back(static_cast<int>(np->pw.size()));
  const KetTable& kt = ket_table(lc, Angular::Spherical);
  bool ok = true;
  for (int j = 1; j < 6; ++j) ok = ok && kt.ngroups[j] == 0;
  const int base = md::nherm(lc - 1);
  for (int gi = 0; ok && gi < kt.ngroups[0]; ++gi) {
    const KetTable::Group& G = kt.groups[0][gi];
    ok = G.hx + G.hy + G.hz == lc;
    np->gmap.push_back(md::herm_index(G.hx, G.hy, G.hz) - base);
  }
  np->ng = ok ? kt.ngroups[0] : -1;
  slot.store(np, std::memory_order_release);
  return ok ? np : nullptr;
}

struct JCtx {
  const ShellPairData* ab;
  const JAuxView* v;
  std::size_t nd;
  const double* in;   // Dh (density side) or coef (potential side)
  std::size_t ldin;   // ldh or ldc
  double omega;
  double* out;        // gamma or Vh
  std::size_t ldout;  // ldg or ldh
  // potential side with the coefficients folded once per call (fold_jcoef): value of group g of view shell t
  // for vector d at fold[d*ldf + foff[t] + g]; nullptr: folded per chunk from in
  const double* fold = nullptr;
  std::size_t ldf = 0;
  const std::size_t* foff = nullptr;
};

// Ket-table fold of one shell's coefficients ci for the entries [gb, ge): sum_e Int_e ci[f_e] in entry order
// (the per-chunk fold of jpot_chunk / jpot_hobson and fold_jcoef share it, hence the same bits)
inline double ket_fold(const KetTable& kt, int gb, int ge, const double* __restrict ci) noexcept {
  double v = 0.0;
  for (int e = gb; e < ge; ++e) v += kt.val[e] * ci[kt.f[e]];
  return v;
}

// T4 products (no fused zero add)
BITE_SIMD_INLINE T4 t4_mul(const T4& a, const T4& b) noexcept {
  T4 r;
  for (int i = 0; i < static_cast<int>(sizeof(r.v) / sizeof(r.v[0])); ++i) r.v[i] = a.v[i] * b.v[i];
  return r;
}
BITE_SIMD_INLINE T4 t4_scale(double a, const T4& b) noexcept {
  T4 r;
  for (int i = 0; i < static_cast<int>(sizeof(r.v) / sizeof(r.v[0])); ++i) r.v[i] = a * b.v[i];
  return r;
}

// one bra primitive pair k and 8 lanes (rk: R^{(lc)} rows, dk: wc-weighted density terms, p*: P - C), compile-time
// tables (every loop unrolled, indices constant): U[r*S8 + 0..8) += Qt[r]
template <int Lb, int lc>
struct HobK {
  static constexpr HobC H = hob_build(Lb, lc);
  using X2 = T4[2];
  template <int x>
  static BITE_SIMD_INLINE void xone(X2* X, const X2* P) noexcept {
    constexpr int par = H.xpar[x], ax = H.xax[x];
    constexpr double iv = H.xinv[x];
    for (int h = 0; h < 2; ++h) {
      if constexpr (par == 0)
        X[x][h] = t4_scale(iv, P[ax][h]);
      else
        X[x][h] = t4_mul(X[par][h], t4_scale(iv, P[ax][h]));
    }
  }
  template <int... x>
  static BITE_SIMD_INLINE void xall(std::integer_sequence<int, x...>, X2* X, const X2* P) noexcept {
    (xone<x + 1>(X, P), ...);
  }
  template <int tt>
  static BITE_SIMD_INLINE void wterm(const double* __restrict rk, std::size_t ld, const double* __restrict dk, T4& a0,
                                     T4& a1) noexcept {
    const double* __restrict r = rk + sz(H.wrow[tt]) * ld;
    t4_fma(dk[tt], t4_load(r), a0);
    t4_fma(dk[tt], t4_load(r + 4), a1);
  }
  template <int w, int... t>
  static BITE_SIMD_INLINE void wsum(std::integer_sequence<int, t...>, const double* __restrict rk, std::size_t ld,
                                    const double* __restrict dk, T4& a0, T4& a1) noexcept {
    (wterm<H.wbeg[w] + t>(rk, ld, dk, a0, a1), ...);
  }
  template <int w>
  static BITE_SIMD_INLINE void wone(const double* __restrict rk, std::size_t ld, const double* __restrict dk,
                                    X2* W) noexcept {
    T4 a0 = t4_zero(), a1 = t4_zero();
    wsum<w>(std::make_integer_sequence<int, H.wbeg[w + 1] - H.wbeg[w]>{}, rk, ld, dk, a0, a1);
    W[w][0] = a0;
    W[w][1] = a1;
  }
  template <int... w>
  static BITE_SIMD_INLINE void wall(std::integer_sequence<int, w...>, const double* __restrict rk, std::size_t ld,
                                    const double* __restrict dk, X2* W) noexcept {
    (wone<w>(rk, ld, dk, W), ...);
  }
  template <int tt>
  static BITE_SIMD_INLINE void qterm(const X2* W, const X2* X, T4& a0, T4& a1) noexcept {
    constexpr int wi = H.qw[tt], xi = H.qx[tt];
    if constexpr (xi == 0) {
      for (int i = 0; i < static_cast<int>(sizeof(a0.v) / sizeof(a0.v[0])); ++i) {
        a0.v[i] = a0.v[i] + W[wi][0].v[i];
        a1.v[i] = a1.v[i] + W[wi][1].v[i];
      }
    } else {
      t4_fmav(W[wi][0], X[xi][0], a0);
      t4_fmav(W[wi][1], X[xi][1], a1);
    }
  }
  template <int q, int... t>
  static BITE_SIMD_INLINE void qsum(std::integer_sequence<int, t...>, const X2* W, const X2* X, T4& a0, T4& a1) noexcept {
    (qterm<H.qbeg[q] + t>(W, X, a0, a1), ...);
  }
  template <int q>
  static BITE_SIMD_INLINE void qone(const X2* W, const X2* X, double* __restrict U, std::size_t S8) noexcept {
    double* __restrict u = U + sz(q) * S8;
    T4 a0 = t4_load(u), a1 = t4_load(u + 4);
    qsum<q>(std::make_integer_sequence<int, H.qbeg[q + 1] - H.qbeg[q]>{}, W, X, a0, a1);
    t4_store(u, a0);
    t4_store(u + 4, a1);
  }
  template <int... q>
  static BITE_SIMD_INLINE void qall(std::integer_sequence<int, q...>, const X2* W, const X2* X, double* __restrict U,
                                    std::size_t S8) noexcept {
    (qone<q>(W, X, U, S8), ...);
  }
  static void run(const double* __restrict rk, std::size_t ld, const double* __restrict dk, const double* __restrict px,
                  const double* __restrict py, const double* __restrict pz, double* __restrict U,
                  std::size_t S8) noexcept {
    X2 X[H.nx], W[H.nw];
    const X2 P[3] = {{t4_load(px), t4_load(px + 4)}, {t4_load(py), t4_load(py + 4)}, {t4_load(pz), t4_load(pz + 4)}};
    xall(std::make_integer_sequence<int, H.nx - 1>{}, X, P);
    wall(std::make_integer_sequence<int, H.nw>{}, rk, ld, dk, W);
    qall(std::make_integer_sequence<int, H.na>{}, W, X, U, S8);
  }
};

using HobFn = void (*)(const double*, std::size_t, const double*, const double*, const double*, const double*, double*,
                       std::size_t) noexcept;
template <int Lb, int lc>
void hob_kb_fn(const double* rk, std::size_t ld, const double* dk, const double* px, const double* py, const double* pz,
               double* U, std::size_t S8) noexcept {
  HobK<Lb, lc>::run(rk, ld, dk, px, py, pz, U, S8);
}
HobFn hob_fn(int Lb, int lc) noexcept {
  if (Lb > kHobMaxLb || lc < 1 || lc > kHobMaxLc) return nullptr;
  static constexpr HobFn tab[kHobMaxLb + 1][kHobMaxLc] = {
      {hob_kb_fn<0, 1>, hob_kb_fn<0, 2>, hob_kb_fn<0, 3>, hob_kb_fn<0, 4>},
      {hob_kb_fn<1, 1>, hob_kb_fn<1, 2>, hob_kb_fn<1, 3>, hob_kb_fn<1, 4>},
      {hob_kb_fn<2, 1>, hob_kb_fn<2, 2>, hob_kb_fn<2, 3>, hob_kb_fn<2, 4>},
      {hob_kb_fn<3, 1>, hob_kb_fn<3, 2>, hob_kb_fn<3, 3>, hob_kb_fn<3, 4>}};
  return tab[Lb][lc - 1];
}

// density side of a chunk of spherical kets lc >= 1 (see PlanH): U[r][s] = sum_k Qt_k[r][s] per row r (a of degree lc),
// then the gamma scatter of jdens_chunk with the values a! sum_{s in i} U[r][s]
void jdens_hobson(const JCtx& cx, const PlanH& P, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const int npp = ab.nprim, nhb = ab.nherm;
  Workspace::Scope scope(ws);
  const AuxChunk ch = view_chunk(*cx.v, shells, nI, ws);
  const LaneTables lt = lane_tables(ab, ch, lc, 0.0, ws, false, lc);
  const std::size_t ld = lt.ldrs;
  const int na = P.na, ng = P.ng, S = lt.S, nw = P.nw, nt = P.nt, nx = P.nx;
  const int nsb = (S + 7) / 8;
  const std::size_t S8 = 8 * sz(nsb);
  double* U = ws.alloc(sz(na) * S8);
  double* Vb = ws.alloc(r8(sz(nI)));
  double* dW = ws.alloc(r8(sz(npp) * sz(nt)));
  const HobFn fn = hob_fn(ab.L, lc);
  double* Wb = fn ? nullptr : ws.alloc(8 * sz(nw));
  double* Xb = fn ? nullptr : ws.alloc(8 * sz(nx));
  double* Ps = fn ? nullptr : ws.alloc(8 * 3 * sz(lc + 1));  // Ps[(ax*(lc+1) + n)*8 + lane] = P_ax / n
  const KetTable& kt = ket_table(lc, Angular::Spherical);
  const int *__restrict wbeg = P.wbeg.data(), *__restrict wrow = P.wrow.data(), *__restrict wbox = P.wbox.data();
  const double* __restrict wc = P.wc.data();
  const int *__restrict xpar = P.xpar.data(), *__restrict xax = P.xax.data(), *__restrict xn = P.xn.data();
  const int *__restrict qbeg = P.qbeg.data(), *__restrict qw = P.qw.data(), *__restrict qx = P.qx.data();
  double inv[11];
  for (int n = 1; n <= lc; ++n) inv[n] = 1.0 / n;
  if (Xb)
    for (int l = 0; l < 8; ++l) Xb[l] = 1.0;
  for (std::size_t d = 0; d < cx.nd; ++d) {
    const double* Dh = cx.in + d * cx.ldin;
    for (int k = 0; k < npp; ++k)
      for (int t = 0; t < nt; ++t) dW[sz(k) * sz(nt) + sz(t)] = wc[t] * Dh[sz(k) * sz(nhb) + sz(wbox[t])];
    std::memset(U, 0, sz(na) * S8 * sizeof(double));
    for (int b = 0; b < nsb; ++b) {
      for (int k = 0; k < npp; ++k) {
        const std::size_t o = sz(k) * sz(S) + 8 * sz(b);
        const double* __restrict rk = lt.Rs + o;
        const double* __restrict dk = dW + sz(k) * sz(nt);
        if (fn) {
          fn(rk, ld, dk, lt.PCx + o, lt.PCy + o, lt.PCz + o, U + 8 * sz(b), S8);
          continue;
        }
        const double* __restrict pc[3] = {lt.PCx + o, lt.PCy + o, lt.PCz + o};
        for (int ax = 0; ax < 3; ++ax) {
          const T4 p0 = t4_load(pc[ax]), p1 = t4_load(pc[ax] + 4);
          for (int n = 1; n <= lc; ++n) {
            double* q = Ps + (sz(ax) * sz(lc + 1) + sz(n)) * 8;
            t4_store(q, t4_scale(inv[n], p0));
            t4_store(q + 4, t4_scale(inv[n], p1));
          }
        }
        for (int x = 1; x < nx; ++x) {  // X[x] = X[parent] P_ax / n
          const double* __restrict xp = Xb + 8 * sz(xpar[x]);
          const double* __restrict ps = Ps + (sz(xax[x]) * sz(lc + 1) + sz(xn[x])) * 8;
          t4_store(Xb + 8 * sz(x), t4_mul(t4_load(xp), t4_load(ps)));
          t4_store(Xb + 8 * sz(x) + 4, t4_mul(t4_load(xp + 4), t4_load(ps + 4)));
        }
        for (int w = 0; w < nw; ++w) {
          T4 a0 = t4_zero(), a1 = t4_zero();
          for (int t = wbeg[w]; t < wbeg[w + 1]; ++t) {
            const double* __restrict r = rk + sz(wrow[t]) * ld;
            t4_fma(dk[t], t4_load(r), a0);
            t4_fma(dk[t], t4_load(r + 4), a1);
          }
          t4_store(Wb + 8 * sz(w), a0);
          t4_store(Wb + 8 * sz(w) + 4, a1);
        }
        for (int g = 0; g < na; ++g) {
          double* __restrict u = U + sz(g) * S8 + 8 * sz(b);
          T4 a0 = t4_load(u), a1 = t4_load(u + 4);
          for (int t = qbeg[g]; t < qbeg[g + 1]; ++t) {
            const double* __restrict wv = Wb + 8 * sz(qw[t]);
            const double* __restrict xv = Xb + 8 * sz(qx[t]);
            t4_fmav(t4_load(wv), t4_load(xv), a0);
            t4_fmav(t4_load(wv + 4), t4_load(xv + 4), a1);
          }
          t4_store(u, a0);
          t4_store(u + 4, a1);
        }
      }
    }
    // gamma scatter as in jdens_chunk, values a! sum_{s in i} U[r][s]
    double* gm = cx.out + d * cx.ldout;
    const std::size_t* __restrict col = ch.col;
    const int* __restrict so = lt.so;
    const int* __restrict kf = kt.f;
    const double* __restrict kv = kt.val;
    for (int gi = 0; gi < ng; ++gi) {
      const int row = P.gmap[sz(gi)];
      const double* __restrict u = U + sz(row) * S8;
      const int gb = kt.groups[0][gi].begin, ge = kt.groups[0][gi].end;
      const double af = P.afac[sz(row)];
      const double* __restrict vr = u;
      if (ch.contracted || af != 1.0) {
        for (int i = 0; i < nI; ++i) {
          double v = u[so[i]];
          for (int s = so[i] + 1; s < so[i + 1]; ++s) v += u[s];
          Vb[i] = v * af;
        }
        vr = Vb;
      }
      for (int e = gb; e < ge; ++e) {
        const double val = kv[e];
        double* __restrict g = gm + kf[e];
        for (int i = 0; i < nI; ++i) g[col[i]] += val * vr[i];
      }
    }
  }
}

void jdens_chunk(const JCtx& cx, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const Angular ang = ab.ang;
  const int npp = ab.nprim, nhb = ab.nherm;
  if (hobson_ok(ab.L, lc) && cx.omega == 0.0 && ang == Angular::Spherical)
    if (const PlanH* P = planh(lc, ab.L)) {
      jdens_hobson(cx, *P, lc, shells, nI, ws);
      return;
    }
  Workspace::Scope scope(ws);
  const AuxChunk ch = view_chunk(*cx.v, shells, nI, ws);
  const LaneTables lt = lane_tables(ab, ch, lc, cx.omega, ws, false);
  const std::size_t ld = lt.ldrs;
  const Plan3& plan = plan3(ang, lc, ab.L);
  const int ng = plan.ngroups, S = lt.S;
  const int nsb = (S + 7) / 8;
  const std::size_t S8 = 8 * sz(nsb);
  double* U = ws.alloc(sz(ng) * S8);
  double* Vb = ws.alloc(r8(sz(nI)));
  const KetTable& kt = ket_table(lc, ang);
  const int* idx = plan.idx.data();
  for (std::size_t d = 0; d < cx.nd; ++d) {
    const double* Dh = cx.in + d * cx.ldin;
    {
      for (int b = 0; b < nsb; ++b) {
        const double* R = lt.Rs + 8 * sz(b);
        int g = 0;
        for (; g + 4 <= ng; g += 4) {
          const int* ip[4] = {idx + sz(g) * sz(nhb), idx + sz(g + 1) * sz(nhb), idx + sz(g + 2) * sz(nhb),
                              idx + sz(g + 3) * sz(nhb)};
          double* up[4] = {U + sz(g) * S8 + 8 * sz(b), U + sz(g + 1) * S8 + 8 * sz(b), U + sz(g + 2) * S8 + 8 * sz(b),
                           U + sz(g + 3) * S8 + 8 * sz(b)};
          jd_tile<4>(npp, nhb, S, ip, Dh, R, ld, up);
        }
        const int rem = ng - g;
        if (rem > 0) {
          const int* ip[3] = {idx + sz(g) * sz(nhb), nullptr, nullptr};
          double* up[3] = {U + sz(g) * S8 + 8 * sz(b), nullptr, nullptr};
          for (int q = 1; q < rem; ++q) {
            ip[q] = idx + sz(g + q) * sz(nhb);
            up[q] = U + sz(g + q) * S8 + 8 * sz(b);
          }
          if (rem == 3)
            jd_tile<3>(npp, nhb, S, ip, Dh, R, ld, up);
          else if (rem == 2)
            jd_tile<2>(npp, nhb, S, ip, Dh, R, ld, up);
          else
            jd_tile<1>(npp, nhb, S, ip, Dh, R, ld, up);
        }
      }
    }
    // gamma: per group the shell values v_i = q_i^j sum_{s in i} U[g][s] (U itself for K = 1, j = 0), then per
    // ket-table entry (f, val) of the group gamma[col_i + f] += val v_i over the shells: every element still gets
    // its terms in group order (one entry per group and function), the inner loop runs over the whole chunk
    // shortcut: still one read-modify-write of gamma per (group, function, shell); summing in Hermite-group space
    // per fold chunk and applying the ket table once would be cheaper but changes the summation order (backlog row 25)
    double* gm = cx.out + d * cx.ldout;
    const std::size_t* __restrict col = ch.col;
    const int* __restrict so = lt.so;
    const int* __restrict kf = kt.f;
    const double* __restrict kv = kt.val;
    for (int gi = 0; gi < ng; ++gi) {
      const double* __restrict u = U + sz(gi) * S8;
      const int j = plan.gj[sz(gi)], gb = plan.gbeg[sz(gi)], ge = plan.gend[sz(gi)];
      const double* __restrict vr = u;
      if (ch.contracted || j > 0) {
        const double* __restrict qj = lt.qp + sz(j) * sz(nI);
        for (int i = 0; i < nI; ++i) {
          double v = u[so[i]];
          for (int s = so[i] + 1; s < so[i + 1]; ++s) v += u[s];
          if (j > 0) v *= qj[i];
          Vb[i] = v;
        }
        vr = Vb;
      }
      for (int e = gb; e < ge; ++e) {
        const double val = kv[e];
        double* __restrict g = gm + kf[e];
        for (int i = 0; i < nI; ++i) g[col[i]] += val * vr[i];
      }
    }
  }
}

// ---- spherical kets, potential side: the transpose of jdens_hobson ------------------------------------------
// Vh[k][h] = sum_{f,i} coef_i[f] d gamma_{f,i} / d D[k][h], with gamma in the Hobson form above:
//   Ca[a](s) = a! sum_f Int[f][a] coef_i[f]                    (s in shell i; 0 for s >= S; per call of the chunk)
//   Y[h1](k,s) = sum_{a >= h1} Ca[a](s) x^(a-h1) / (a-h1)!     (the Q terms read backwards, |h1| <= min(lc, Lb))
//   Vh[k][h] += sum_s sum_{h1 + h2 = h} binom(h, h1) Y[h1](k,s) R^{(lc)}_{h2}(k,s)   (the W terms grouped by box h)
// Accumulated over the slot blocks in 8 lanes per box, then summed horizontally in jp_tile's fixed order.

// compile-time tables, every loop unrolled: one bra primitive pair k and 8 lanes; acc[h*8 + 0..8) += lane terms
template <int Lb, int lc>
struct HobPK {
  static constexpr HobC H = hob_build(Lb, lc);
  static constexpr HobT T = hob_transpose(H);
  using X2 = T4[2];
  template <int tt>
  static BITE_SIMD_INLINE void yterm(const X2* X, const T4& c0, const T4& c1, X2* Y) noexcept {
    constexpr int wi = H.qw[tt], xi = H.qx[tt];
    if constexpr (xi == 0) {
      for (int i = 0; i < static_cast<int>(sizeof(c0.v) / sizeof(c0.v[0])); ++i) {
        Y[wi][0].v[i] = Y[wi][0].v[i] + c0.v[i];
        Y[wi][1].v[i] = Y[wi][1].v[i] + c1.v[i];
      }
    } else {
      t4_fmav(X[xi][0], c0, Y[wi][0]);
      t4_fmav(X[xi][1], c1, Y[wi][1]);
    }
  }
  template <int q, int... t>
  static BITE_SIMD_INLINE void ysum(std::integer_sequence<int, t...>, const X2* X, const T4& c0, const T4& c1,
                                    X2* Y) noexcept {
    (yterm<H.qbeg[q] + t>(X, c0, c1, Y), ...);
  }
  template <int q>
  static BITE_SIMD_INLINE void yone(const X2* X, const double* __restrict ca, std::size_t S8, X2* Y) noexcept {
    const double* __restrict c = ca + sz(q) * S8;
    const T4 c0 = t4_load(c), c1 = t4_load(c + 4);
    ysum<q>(std::make_integer_sequence<int, H.qbeg[q + 1] - H.qbeg[q]>{}, X, c0, c1, Y);
  }
  template <int... q>
  static BITE_SIMD_INLINE void yall(std::integer_sequence<int, q...>, const X2* X, const double* __restrict ca,
                                    std::size_t S8, X2* Y) noexcept {
    (yone<q>(X, ca, S8, Y), ...);
  }
  template <int tt>
  static BITE_SIMD_INLINE void pterm(const double* __restrict rk, std::size_t ld, const X2* Y, T4& a0, T4& a1) noexcept {
    const double* __restrict r = rk + sz(T.prow[tt]) * ld;
    t4_fma(T.pc[tt], t4_mul(Y[T.pw[tt]][0], t4_load(r)), a0);
    t4_fma(T.pc[tt], t4_mul(Y[T.pw[tt]][1], t4_load(r + 4)), a1);
  }
  template <int b, int... t>
  static BITE_SIMD_INLINE void psum(std::integer_sequence<int, t...>, const double* __restrict rk, std::size_t ld,
                                    const X2* Y, T4& a0, T4& a1) noexcept {
    (pterm<T.pbeg[b] + t>(rk, ld, Y, a0, a1), ...);
  }
  template <int b>
  static BITE_SIMD_INLINE void pone(const double* __restrict rk, std::size_t ld, const X2* Y, double* __restrict acc) noexcept {
    double* __restrict a = acc + 8 * sz(b);
    T4 a0 = t4_load(a), a1 = t4_load(a + 4);
    psum<b>(std::make_integer_sequence<int, T.pbeg[b + 1] - T.pbeg[b]>{}, rk, ld, Y, a0, a1);
    t4_store(a, a0);
    t4_store(a + 4, a1);
  }
  template <int... b>
  static BITE_SIMD_INLINE void pall(std::integer_sequence<int, b...>, const double* __restrict rk, std::size_t ld,
                                    const X2* Y, double* __restrict acc) noexcept {
    (pone<b>(rk, ld, Y, acc), ...);
  }
  static void run(const double* __restrict rk, std::size_t ld, const double* __restrict ca, std::size_t S8,
                  const double* __restrict px, const double* __restrict py, const double* __restrict pz,
                  double* __restrict acc) noexcept {
    X2 X[H.nx], Y[H.nw];
    const X2 P[3] = {{t4_load(px), t4_load(px + 4)}, {t4_load(py), t4_load(py + 4)}, {t4_load(pz), t4_load(pz + 4)}};
    HobK<Lb, lc>::xall(std::make_integer_sequence<int, H.nx - 1>{}, X, P);
    for (int w = 0; w < H.nw; ++w) Y[w][0] = Y[w][1] = t4_zero();
    yall(std::make_integer_sequence<int, H.na>{}, X, ca, S8, Y);
    pall(std::make_integer_sequence<int, T.nb>{}, rk, ld, Y, acc);
  }
};

using HobPFn = void (*)(const double*, std::size_t, const double*, std::size_t, const double*, const double*,
                        const double*, double*) noexcept;
template <int Lb, int lc>
void hobp_kb_fn(const double* rk, std::size_t ld, const double* ca, std::size_t S8, const double* px, const double* py,
                const double* pz, double* acc) noexcept {
  HobPK<Lb, lc>::run(rk, ld, ca, S8, px, py, pz, acc);
}
HobPFn hobp_fn(int Lb, int lc) noexcept {
  if (Lb > kHobMaxLb || lc < 1 || lc > kHobMaxLc) return nullptr;
  static constexpr HobPFn tab[kHobMaxLb + 1][kHobMaxLc] = {
      {hobp_kb_fn<0, 1>, hobp_kb_fn<0, 2>, hobp_kb_fn<0, 3>, hobp_kb_fn<0, 4>},
      {hobp_kb_fn<1, 1>, hobp_kb_fn<1, 2>, hobp_kb_fn<1, 3>, hobp_kb_fn<1, 4>},
      {hobp_kb_fn<2, 1>, hobp_kb_fn<2, 2>, hobp_kb_fn<2, 3>, hobp_kb_fn<2, 4>},
      {hobp_kb_fn<3, 1>, hobp_kb_fn<3, 2>, hobp_kb_fn<3, 3>, hobp_kb_fn<3, 4>}};
  return tab[Lb][lc - 1];
}

// potential side of a chunk of spherical kets lc >= 1 (see PlanH and the comment above HobPK)
void jpot_hobson(const JCtx& cx, const PlanH& P, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const int npp = ab.nprim, nhb = ab.nherm;
  Workspace::Scope scope(ws);
  const AuxChunk ch = view_chunk(*cx.v, shells, nI, ws);
  const LaneTables lt = lane_tables(ab, ch, lc, 0.0, ws, false, lc);
  const std::size_t ld = lt.ldrs;
  const int na = P.na, ng = P.ng, S = lt.S, nw = P.nw, nx = P.nx, nb = P.nb;
  const int nsb = (S + 7) / 8;
  const std::size_t S8 = 8 * sz(nsb);
  double* Ca = ws.alloc(sz(na) * S8);
  double* acc = ws.alloc(8 * sz(nb));
  const HobPFn fn = hobp_fn(ab.L, lc);
  double* Yb = fn ? nullptr : ws.alloc(8 * sz(nw));
  double* Xb = fn ? nullptr : ws.alloc(8 * sz(nx));
  double* Ps = fn ? nullptr : ws.alloc(8 * 3 * sz(lc + 1));  // Ps[(ax*(lc+1) + n)*8 + lane] = P_ax / n
  const KetTable& kt = ket_table(lc, Angular::Spherical);
  const int *__restrict xpar = P.xpar.data(), *__restrict xax = P.xax.data(), *__restrict xn = P.xn.data();
  const int *__restrict qbeg = P.qbeg.data(), *__restrict qw = P.qw.data(), *__restrict qx = P.qx.data();
  const int *__restrict pbeg = P.pbeg.data(), *__restrict pw = P.pw.data(), *__restrict prow = P.prow.data();
  const double* __restrict pc = P.pc.data();
  const int* __restrict so = lt.so;
  double inv[11];
  for (int n = 1; n <= lc; ++n) inv[n] = 1.0 / n;
  if (Xb)
    for (int l = 0; l < 8; ++l) Xb[l] = 1.0;
  for (std::size_t d = 0; d < cx.nd; ++d) {
    const double* cv = cx.in + d * cx.ldin;
    const double* fv = cx.fold ? cx.fold + d * cx.ldf : nullptr;
    // Ca[row][s] = a! sum_f Int[f][a] coef_i[f], replicated over the slots of shell i (rows without a group: 0);
    // the sum from the call's fold if there is one (group gi of a Hobson ket = flat group index gi, j = 0 only)
    std::memset(Ca, 0, sz(na) * S8 * sizeof(double));
    for (int gi = 0; gi < ng; ++gi) {
      const int row = P.gmap[sz(gi)];
      const int gb = kt.groups[0][gi].begin, ge = kt.groups[0][gi].end;
      const double af = P.afac[sz(row)];
      double* __restrict cl = Ca + sz(row) * S8;
      for (int i = 0; i < nI; ++i) {
        double v = fv ? fv[cx.foff[shells[i]] + sz(gi)] : ket_fold(kt, gb, ge, cv + ch.col[i]);
        v *= af;
        for (int s = so[i]; s < so[i + 1]; ++s) cl[s] = v;
      }
    }
    double* vh = cx.out + d * cx.ldout;
    for (int k = 0; k < npp; ++k) {
      std::memset(acc, 0, 8 * sz(nb) * sizeof(double));
      for (int b = 0; b < nsb; ++b) {
        const std::size_t o = sz(k) * sz(S) + 8 * sz(b);
        const double* __restrict rk = lt.Rs + o;
        const double* __restrict ca = Ca + 8 * sz(b);
        if (fn) {
          fn(rk, ld, ca, S8, lt.PCx + o, lt.PCy + o, lt.PCz + o, acc);
          continue;
        }
        const double* __restrict pcx[3] = {lt.PCx + o, lt.PCy + o, lt.PCz + o};
        for (int ax = 0; ax < 3; ++ax) {
          const T4 p0 = t4_load(pcx[ax]), p1 = t4_load(pcx[ax] + 4);
          for (int n = 1; n <= lc; ++n) {
            double* q = Ps + (sz(ax) * sz(lc + 1) + sz(n)) * 8;
            t4_store(q, t4_scale(inv[n], p0));
            t4_store(q + 4, t4_scale(inv[n], p1));
          }
        }
        for (int x = 1; x < nx; ++x) {  // X[x] = X[parent] P_ax / n
          const double* __restrict xp = Xb + 8 * sz(xpar[x]);
          const double* __restrict ps = Ps + (sz(xax[x]) * sz(lc + 1) + sz(xn[x])) * 8;
          t4_store(Xb + 8 * sz(x), t4_mul(t4_load(xp), t4_load(ps)));
          t4_store(Xb + 8 * sz(x) + 4, t4_mul(t4_load(xp + 4), t4_load(ps + 4)));
        }
        std::memset(Yb, 0, 8 * sz(nw) * sizeof(double));
        for (int g = 0; g < na; ++g) {  // Y[qw] += X[qx] Ca[g]
          const double* __restrict c = ca + sz(g) * S8;
          const T4 c0 = t4_load(c), c1 = t4_load(c + 4);
          for (int t = qbeg[g]; t < qbeg[g + 1]; ++t) {
            double* __restrict y = Yb + 8 * sz(qw[t]);
            const double* __restrict xv = Xb + 8 * sz(qx[t]);
            T4 y0 = t4_load(y), y1 = t4_load(y + 4);
            t4_fmav(t4_load(xv), c0, y0);
            t4_fmav(t4_load(xv + 4), c1, y1);
            t4_store(y, y0);
            t4_store(y + 4, y1);
          }
        }
        for (int h = 0; h < nb; ++h) {
          double* __restrict a = acc + 8 * sz(h);
          T4 a0 = t4_load(a), a1 = t4_load(a + 4);
          for (int t = pbeg[h]; t < pbeg[h + 1]; ++t) {
            const double* __restrict r = rk + sz(prow[t]) * ld;
            const double* __restrict y = Yb + 8 * sz(pw[t]);
            t4_fma(pc[t], t4_mul(t4_load(y), t4_load(r)), a0);
            t4_fma(pc[t], t4_mul(t4_load(y + 4), t4_load(r + 4)), a1);
          }
          t4_store(a, a0);
          t4_store(a + 4, a1);
        }
      }
      double* __restrict vk = vh + sz(k) * sz(nhb);
      for (int h = 0; h < nb; ++h) {
        const double* t = acc + 8 * sz(h);
        vk[h] += ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
      }
    }
  }
}

void jpot_chunk(const JCtx& cx, int lc, const int* shells, int nI, Workspace& ws) {
  const ShellPairData& ab = *cx.ab;
  const Angular ang = ab.ang;
  const int npp = ab.nprim, nhb = ab.nherm;
  if (hobson_ok(ab.L, lc) && cx.omega == 0.0 && ang == Angular::Spherical)
    if (const PlanH* P = planh(lc, ab.L)) {
      jpot_hobson(cx, *P, lc, shells, nI, ws);
      return;
    }
  Workspace::Scope scope(ws);
  const AuxChunk ch = view_chunk(*cx.v, shells, nI, ws);
  const LaneTables lt = lane_tables(ab, ch, lc, cx.omega, ws, false);
  const std::size_t ld = lt.ldrs;
  const Plan3& plan = plan3(ang, lc, ab.L);
  const KetTable& kt = ket_table(lc, ang);
  const int ng = plan.ngroups, S = lt.S;
  const int nsb = (S + 7) / 8;
  const std::size_t S8 = 8 * sz(nsb);
  double* Cl = ws.alloc(sz(ng) * S8);
  const int* idx = plan.idx.data();
  for (std::size_t d = 0; d < cx.nd; ++d) {
    const double* cv = cx.in + d * cx.ldin;
    const double* fv = cx.fold ? cx.fold + d * cx.ldf : nullptr;
    for (int gi = 0; gi < ng; ++gi) {
      const int j = plan.gj[sz(gi)], gb = plan.gbeg[sz(gi)], ge = plan.gend[sz(gi)];
      double* __restrict cl = Cl + sz(gi) * S8;
      for (int i = 0; i < nI; ++i) {
        double v = fv ? fv[cx.foff[shells[i]] + sz(gi)] : ket_fold(kt, gb, ge, cv + ch.col[i]);
        if (j > 0) v *= lt.qp[j * nI + i];
        for (int s = lt.so[i]; s < lt.so[i + 1]; ++s) cl[s] = v;
      }
      for (std::size_t s = sz(S); s < S8; ++s) cl[s] = 0.0;
    }
    double* vh = cx.out + d * cx.ldout;
    for (int k = 0; k < npp; ++k) {
      const double* rk = lt.Rs + sz(k) * sz(S);
      double* vk = vh + sz(k) * sz(nhb);
      int h = 0;
      for (; h + 4 <= nhb; h += 4) jp_tile<4>(ng, nsb, nhb, h, idx, Cl, S8, rk, ld, vk + h);
      switch (nhb - h) {
        case 3: jp_tile<3>(ng, nsb, nhb, h, idx, Cl, S8, rk, ld, vk + h); break;
        case 2: jp_tile<2>(ng, nsb, nhb, h, idx, Cl, S8, rk, ld, vk + h); break;
        case 1: jp_tile<1>(ng, nsb, nhb, h, idx, Cl, S8, rk, ld, vk + h); break;
        default: break;
      }
    }
  }
}

// Groups the batched shells sel[0..n) of a view by angular momentum (stable; a selection already sorted by
// l, as the drivers pass it, needs no reordering) and runs fn(lc, shells, nI) per chunk (shells: view
// indices); the others go to other(t) first, in selection order. Chunk size: R table and lane budgets.
template <class Fn, class Other>
void for_jchunks(const ShellPairData& ab, const JAuxView& v, const std::uint32_t* sel, int n, Workspace& ws, Fn&& fn,
                 Other&& other) {
  Workspace::Scope scope(ws);
  int* list = reinterpret_cast<int*>(ws.alloc(sz(n) + 1));  // two int arrays of n
  int* lsort = list + n;
  const int* __restrict kind = v.kind;
  const int* __restrict lv = v.l;
  int m = 0, lprev = 0;
  bool sorted = true;
  for (int q = 0; q < n; ++q) {
    const int t = static_cast<int>(sel[q]);
    const int k = kind[t];
    if (k == 0) continue;
    if (k == 2) {
      other(t);
      continue;
    }
    sorted = sorted && lv[t] >= lprev;
    lprev = lv[t];
    list[m++] = t;
  }
  if (!sorted) {  // stable counting sort by l
    int start[12] = {};
    for (int q = 0; q < m; ++q) ++start[lv[list[q]] + 1];
    for (int l = 0; l < 11; ++l) start[l + 1] += start[l];
    for (int q = 0; q < m; ++q) lsort[start[lv[list[q]]]++] = list[q];
    list = lsort;
  }
  const int npp = ab.nprim;
  const int* __restrict so = v.so;
  int i = 0;
  while (i < m) {
    const int lc = lv[list[i]];
    const std::size_t nh0 = sz(md::nherm(ab.L + lc));
    int nI = 0, S = 0;
    while (i + nI < m && lv[list[i + nI]] == lc) {
      const int t = list[i + nI];
      const int K = so[t + 1] - so[t];
      const std::size_t lanes = sz(npp) * sz(S + K);
      if (nI > 0 && (lanes * nh0 > kJRBudget || lanes > kJMaxLanes)) break;
      S += K;
      ++nI;
    }
    fn(lc, list + i, nI);
    i += nI;
  }
}

// tables of one call's list (validated as the list overloads always did), in ws (caller's scope)
JAuxView list_view(const ShellPairData& ab, std::span<const ShellPairData* const> cs, const std::size_t* col_off,
                   Workspace& ws) {
  const std::size_t n = cs.size();
  for (const ShellPairData* c : cs) {
    if (!c->one_centre)
      throw std::invalid_argument("bite::kernel::coulomb_3c_j*: expects a two-centre pair and one-centre shells");
    if (c->ang != ab.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  }
  const std::size_t S = count_jslots(cs.data(), n), S8 = r8(S + 8), n8 = r8(n + 1);
  int* ib = reinterpret_cast<int*>(ws.alloc(3 * n8 / 2 + 1));
  double* db = ws.alloc(5 * S8 + n8);
  JAuxView v;
  int *l = ib, *kind = ib + n8, *so = ib + 2 * n8;
  double *q = db, *cx = q + S8, *cy = cx + S8, *cz = cy + S8, *wq = cz + S8, *q0 = wq + S8;
  fill_jaux(cs.data(), n, l, kind, so, q0, q, cx, cy, cz, wq);
  v.cs = cs.data();
  v.col = col_off;
  v.l = l, v.kind = kind, v.so = so;
  v.q = q, v.cx = cx, v.cy = cy, v.cz = cz, v.wq = wq, v.q0 = q0;
  return v;
}

JAuxView set_view(const JAuxSet& s) {
  JAuxView v;
  v.cs = s.cs.data();
  v.col = s.col.data();
  v.l = s.l.data(), v.kind = s.kind.data(), v.so = s.so.data();
  v.q = s.q.data(), v.cx = s.cx.data(), v.cy = s.cy.data(), v.cz = s.cz.data(), v.wq = s.wq.data();
  v.q0 = s.q0.data();
  return v;
}

std::uint32_t* iota_sel(std::size_t n, Workspace& ws) {
  std::uint32_t* s = reinterpret_cast<std::uint32_t*>(ws.alloc(n / 2 + 1));
  for (std::size_t i = 0; i < n; ++i) s[i] = static_cast<std::uint32_t>(i);
  return s;
}

void jdens_run(const ShellPairData& ab, std::size_t nd, const double* Dh, std::size_t ldh, const double* Dp,
               const JAuxView& v, const std::uint32_t* sel, std::size_t n, std::size_t ldg, double omega, Workspace& ws,
               double* gamma) {
  const int nrows = ab.nrows;
  const JCtx cx{&ab, &v, nd, Dh, ldh, omega, gamma, ldg};
  for_jchunks(
      ab, v, sel, static_cast<int>(n), ws, [&](int lc, const int* shells, int nI) { jdens_chunk(cx, lc, shells, nI, ws); },
      [&](int t) {  // AO block, contracted with the AO pair density
        Workspace::Scope s2(ws);
        const ShellPairData& c = *v.cs[t];
        const int nc = c.ncontr_a * c.nfa;
        double* blk = ws.alloc(sz(nrows) * sz(nc));
        coulomb_3c(ab, c, omega, ws, blk);
        for (std::size_t d = 0; d < nd; ++d) {
          double* g = gamma + d * ldg + v.col[t];
          const double* dp = Dp + d * sz(nrows);
          for (int r = 0; r < nrows; ++r) {
            const double w = dp[r];
            const double* b = blk + sz(r) * sz(nc);
            for (int f = 0; f < nc; ++f) g[f] += w * b[f];
          }
        }
      });
}

void jpot_run(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc, const JAuxView& v,
              const std::uint32_t* sel, std::size_t n, double omega, Workspace& ws, double* Vh, std::size_t ldh,
              double* Jrow, const JCoefFold* fold = nullptr) {
  const int nrows = ab.nrows;
  JCtx cx{&ab, &v, nd, coef, ldc, omega, Vh, ldh};
  if (fold) {
    cx.fold = fold->v.data();
    cx.ldf = fold->ld;
    cx.foff = fold->off.data();
  }
  for_jchunks(
      ab, v, sel, static_cast<int>(n), ws, [&](int lc, const int* shells, int nI) { jpot_chunk(cx, lc, shells, nI, ws); },
      [&](int t) {  // AO block, contracted with the coefficients
        Workspace::Scope s2(ws);
        const ShellPairData& c = *v.cs[t];
        const int nc = c.ncontr_a * c.nfa;
        double* blk = ws.alloc(sz(nrows) * sz(nc));
        coulomb_3c(ab, c, omega, ws, blk);
        for (std::size_t d = 0; d < nd; ++d) {
          const double* cv = coef + d * ldc + v.col[t];
          double* j = Jrow + d * sz(nrows);
          for (int r = 0; r < nrows; ++r) {
            const double* b = blk + sz(r) * sz(nc);
            double s = 0.0;
            for (int f = 0; f < nc; ++f) s += b[f] * cv[f];
            j[r] += s;
          }
        }
      });
}

}  // namespace

void coulomb_3c(const ShellPairData& ab, std::span<const ShellPairData* const> cs, const std::size_t* col_off,
                std::size_t ldo, double omega, Workspace& ws, double* out) {
  const int n = static_cast<int>(cs.size());
  if (n == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c: expects a two-centre pair and one-centre shells");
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
      throw std::invalid_argument("bite::kernel::coulomb_3c: expects a two-centre pair and one-centre shells");
    if (c.ang != ab.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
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

// =================================================================================================
// J-engine entry points
// =================================================================================================

void hermite_density(const ShellPairData& ab, std::size_t nd, const double* Dp, std::size_t ldh, double* Dh) {
  const int nrows = ab.nrows, nrp = ab.nrows_pad, nk = ab.nprim * ab.nherm;
  for (std::size_t d = 0; d < nd; ++d) {
    const double* __restrict dp = Dp + d * sz(nrows);
    double* __restrict dh = Dh + d * ldh;
    for (int kh = 0; kh < nk; ++kh) {
      const double* __restrict e = ab.E + sz(kh) * sz(nrp);
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      int r = 0;
      for (; r + 4 <= nrows; r += 4) {
        s0 += e[r] * dp[r];
        s1 += e[r + 1] * dp[r + 1];
        s2 += e[r + 2] * dp[r + 2];
        s3 += e[r + 3] * dp[r + 3];
      }
      for (; r < nrows; ++r) s0 += e[r] * dp[r];
      dh[kh] = (s0 + s1) + (s2 + s3);
    }
  }
}

void hermite_apply(const ShellPairData& ab, std::size_t nd, const double* Vh, std::size_t ldh, double* Jrow) {
  const int nrows = ab.nrows, nrp = ab.nrows_pad, nk = ab.nprim * ab.nherm;
  for (std::size_t d = 0; d < nd; ++d) {
    const double* __restrict vh = Vh + d * ldh;
    double* __restrict j = Jrow + d * sz(nrows);
    for (int kh = 0; kh < nk; ++kh) {
      const double v = vh[kh];
      if (v == 0.0) continue;
      const double* __restrict e = ab.E + sz(kh) * sz(nrp);
      for (int r = 0; r < nrows; ++r) j[r] += e[r] * v;
    }
  }
}

void coulomb_3c_jdens(const ShellPairData& ab, std::size_t nd, const double* Dh, std::size_t ldh, const double* Dp,
                      std::span<const ShellPairData* const> cs, const std::size_t* col_off, std::size_t ldg, double omega,
                      Workspace& ws, double* gamma) {
  if (cs.empty() || nd == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jdens: expects a two-centre pair and one-centre shells");
  if (ab.nprim == 0) return;
  Workspace::Scope scope(ws);
  const JAuxView v = list_view(ab, cs, col_off, ws);
  jdens_run(ab, nd, Dh, ldh, Dp, v, iota_sel(cs.size(), ws), cs.size(), ldg, omega, ws, gamma);
}

JAuxSet make_jaux_set(std::span<const ShellPairData* const> cs, std::span<const std::size_t> col_off) {
  if (col_off.size() != cs.size()) throw std::invalid_argument("bite::kernel::make_jaux_set: one offset per shell");
  JAuxSet s;
  const std::size_t n = cs.size();
  if (n > 0) s.ang = cs[0]->ang;
  for (const ShellPairData* c : cs) {
    if (!c->one_centre) throw std::invalid_argument("bite::kernel::make_jaux_set: expects one-centre shells");
    if (c->ang != s.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  }
  s.cs.assign(cs.begin(), cs.end());
  s.col.assign(col_off.begin(), col_off.end());
  s.l.resize(n);
  s.kind.resize(n);
  s.so.resize(n + 1);
  s.q0.resize(n);
  const std::size_t S = count_jslots(cs.data(), n) + 8;
  for (std::vector<double>* a : {&s.q, &s.cx, &s.cy, &s.cz, &s.wq}) a->resize(S);
  fill_jaux(cs.data(), n, s.l.data(), s.kind.data(), s.so.data(), s.q0.data(), s.q.data(), s.cx.data(), s.cy.data(),
            s.cz.data(), s.wq.data());
  return s;
}

void coulomb_3c_jdens(const ShellPairData& ab, std::size_t nd, const double* Dh, std::size_t ldh, const double* Dp,
                      const JAuxSet& set, std::span<const std::uint32_t> sel, std::size_t ldg, double omega,
                      Workspace& ws, double* gamma) {
  if (sel.empty() || nd == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jdens: expects a two-centre pair and one-centre shells");
  if (ab.nprim == 0) return;
  if (set.ang != ab.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  jdens_run(ab, nd, Dh, ldh, Dp, set_view(set), sel.data(), sel.size(), ldg, omega, ws, gamma);
}

void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc, const JAuxSet& set,
                     std::span<const std::uint32_t> sel, double omega, Workspace& ws, double* Vh, std::size_t ldh,
                     double* Jrow) {
  if (sel.empty() || nd == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jpot: expects a two-centre pair and one-centre shells");
  if (ab.nprim == 0) return;
  if (set.ang != ab.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  jpot_run(ab, nd, coef, ldc, set_view(set), sel.data(), sel.size(), omega, ws, Vh, ldh, Jrow);
}

JCoefFold fold_jcoef(const JAuxSet& set, std::size_t nd, const double* coef, std::size_t ldc) {
  JCoefFold F;
  const std::size_t n = set.size();
  F.nd = nd;
  F.off.assign(n + 1, 0);
  std::size_t m = 0;
  for (std::size_t t = 0; t < n; ++t) {
    F.off[t] = m;
    if (set.kind[t] != 1) continue;
    const KetTable& kt = ket_table(set.l[t], set.ang);
    for (int j = 0; j < 6; ++j) m += sz(kt.ngroups[j]);
  }
  F.off[n] = m;
  F.ld = m;
  F.v.resize(nd * m);
  for (std::size_t d = 0; d < nd; ++d)
    for (std::size_t t = 0; t < n; ++t) {
      if (set.kind[t] != 1) continue;
      const KetTable& kt = ket_table(set.l[t], set.ang);
      const double* ci = coef + d * ldc + set.col[t];
      double* fv = F.v.data() + d * m + F.off[t];
      for (int j = 0; j < 6; ++j)  // the flat group order of plan3 (Hobson kets: j = 0 only)
        for (int gi = 0; gi < kt.ngroups[j]; ++gi)
          *fv++ = ket_fold(kt, kt.groups[j][gi].begin, kt.groups[j][gi].end, ci);
    }
  return F;
}

void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc, const JAuxSet& set,
                     const JCoefFold& fold, std::span<const std::uint32_t> sel, double omega, Workspace& ws, double* Vh,
                     std::size_t ldh, double* Jrow) {
  if (sel.empty() || nd == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jpot: expects a two-centre pair and one-centre shells");
  if (ab.nprim == 0) return;
  if (set.ang != ab.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  if (fold.nd < nd || fold.off.size() != set.size() + 1)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jpot: coefficient fold not built for this set and nd");
  jpot_run(ab, nd, coef, ldc, set_view(set), sel.data(), sel.size(), omega, ws, Vh, ldh, Jrow, &fold);
}

void coulomb_3c_jpot(const ShellPairData& ab, std::size_t nd, const double* coef, std::size_t ldc,
                     std::span<const ShellPairData* const> cs, const std::size_t* col_off, double omega, Workspace& ws,
                     double* Vh, std::size_t ldh, double* Jrow) {
  if (cs.empty() || nd == 0) return;
  if (ab.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_jpot: expects a two-centre pair and one-centre shells");
  if (ab.nprim == 0) return;
  Workspace::Scope scope(ws);
  const JAuxView v = list_view(ab, cs, col_off, ws);
  jpot_run(ab, nd, coef, ldc, v, iota_sel(cs.size(), ws), cs.size(), omega, ws, Vh, ldh, Jrow);
}

}  // namespace bite::kernel
