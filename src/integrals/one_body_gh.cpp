// Overlap, kinetic energy and multipole integrals <a| op |b> by Gauss-Hermite quadrature, SIMD over
// primitive pairs (used by kernel::overlap / kinetic / multipole, one_electron.cpp).
//
// Formulation (1-D; every operator here is a sum of products of x, y and z factors):
//   * exp(-a x_A^2 - b x_B^2) = exp(-mu X_AB^2) exp(-p (x - P)^2), p = a + b, mu = ab/p, with
//     X_PA = -(b/p) X_AB, X_PB = (a/p) X_AB, X_PO = X_PA + (A - O)  (centre differences only).
//   * D^e_{ij} = int x_A^i x_B^j x_O^e exp(..) dx = exp(-mu X_AB^2) sqrt(pi/p)
//                  sum_n w_n (X_PA + u_n)^i (X_PB + u_n)^j (X_PO + u_n)^e,   u_n = r_n / sqrt(p),
//     with the N = (i + j + e)/2 + 1 point Gauss-Hermite rule: exact, no recursion, no shift between
//     centres (cf. overlap_3c.cpp). Overlap: S = D^0; multipole x_O^ex y_O^ey z_O^ez: D^ex D^ey D^ez.
//   * Kinetic, symmetric (gradient) form  <a|-1/2 nabla^2|b> = 1/2 int nabla a . nabla b:
//         T^x_{ij} = 1/2 int g_i^A(x) g_j^B(x) exp(..) dx,  g_i^A = i x_A^(i-1) - 2a x_A^(i+1)
//     (d/dx of x_A^i e^{-a x_A^2}), evaluated at the nodes like D (degree i + j + 2), and
//     T = T^x S^y S^z + S^x T^y S^z + S^x S^y T^z. Unlike the ket-only form
//     b(2j+1) S_ij - 2b^2 S_{i,j+2} - j(j-1)/2 S_{i,j-2}, whose terms are of size b S and cancel down to
//     ~ (ab/p) S for a tight ket (losing log10(p/a) digits), the integrand here has no artificial
//     cancellation, and T(a,b) = T(b,a)^T by construction.
//   * The prefactor exp(-mu X_AB^2) (pi/p)^(3/2), and for segmented shells the coefficient product,
//     are folded into the x tables; general contractions are accumulated with per-lane weights.
// Implementation: pass 1 computes the primitive-pair geometry in SoA arrays (SIMD over pairs, SIMD
// exp); pass 2 builds the 1-D tables of W pairs at once (lanes = pairs) and accumulates the products
// per lane; one horizontal sum per block element at the end (fixed order: deterministic). Classes
// with la, lb <= 3 (and multipole order <= 2) use compile-time specialised pass-2 code.
// Spherical output: overlap / kinetic fold the l = 0 / l = 1 cart->sph factor and permutation into
// the prefactor and the component order and transform only l >= 2 indices; multipoles produce the
// contracted cartesian block and apply exactly the transformation sequence of kernel::cart_to_sph
// (so the spherical block equals cart_to_sph_2 of the cartesian one, bit for bit).
// Second centre derivatives d2/dA_u dA_v of the overlap and the kinetic energy (kinds 4, 5): see
// pass2_hess below (balanced 1-D forms, runtime sizes only).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "integrals/kernels.hpp"
#include "integrals/overlap_pair.hpp"
#include "integrals/simd_exp.hpp"
#include "math/cart2sph.hpp"
#include "math/simd.hpp"

namespace bite::kernel {

namespace {

using simd::vd;
constexpr int W = simd::width;
constexpr int kMaxL = 10;
constexpr double kPi = 3.14159265358979323846;
constexpr int kOverlap = 0, kKinetic = 1, kMultipole = 2, kOverlapDeriv = 3, kOverlapHess = 4, kKineticHess = 5;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("bite::kernel: shell angular momentum outside [0, 10]");
}

const gh::CartPowers kP1Sph = {3, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}};  // l = 1 in spherical order y, z, x
constexpr double kF0 = 0.28209479177387814347;  // sqrt(1/(4 pi)): l = 0 cart->sph factor
constexpr double kF1 = 0.48860251190291992159;  // sqrt(3/(4 pi)): l = 1 cart->sph factors

// SoA pass-1 records, field f of pair t at R[f * stride + t]
enum Field { fScale = 0, fSig, fPA, fPB = fPA + 3, fPO = fPB + 3, fB = fPO + 3, fA, kFields };

struct Ctx {
  const double* R;
  std::size_t stride;  // record stride (multiple of W)
  int nvec;            // vectors of W pairs
  int la, lb, order;
  const gh::CartPowers *pa, *pb, *pm;  // component orders (pm: multipole monomials)
  double* accv;                        // [Kab][ncomp][nca][ncb][W]
  bool seg;
  int Kab;
  const double* wpair;  // [stride][Kab] contraction weights (general contraction)
  double* wv;           // scratch [Kab][W]
};

inline void lane_weights(const Ctx& x, std::size_t t0) noexcept {
  for (int l = 0; l < W; ++l)
    for (int k = 0; k < x.Kab; ++k) x.wv[sz(k) * W + sz(l)] = x.wpair[(t0 + sz(l)) * sz(x.Kab) + sz(k)];
}

inline void accumulate(const Ctx& x, std::size_t e, std::size_t nel, vd v) noexcept {
  if (x.seg) {
    double* a = x.accv + e * W;
    simd::store(a, simd::load(a) + v);
    return;
  }
  for (int k = 0; k < x.Kab; ++k) {
    double* a = x.accv + (sz(k) * nel + e) * W;
    simd::store(a, simd::load(a) + simd::load(x.wv + sz(k) * W) * v);
  }
}

// ---- pass 2, compile-time sizes ---------------------------------------------------------------
template <int LA, int LB, int KIND, int ORD>
void pass2_fixed(const Ctx& x) noexcept {
  constexpr int KIN = KIND == kKinetic ? 1 : 0;
  constexpr int DER = KIND == kOverlapDeriv ? 1 : 0;  // d/dA of the overlap: G^x S^y S^z, S^x G^y S^z, S^x S^y G^z
  constexpr int NA = LA + 1, NB = LB + 1;  // table extents
  constexpr int MA = NA + (KIN | DER), MB = NB + KIN;  // powers needed (gradients: one more)
  constexpr int NE = KIND == kMultipole ? ORD + 1 : 1;
  constexpr int N = (LA + LB + 2 * KIN + DER + NE - 1) / 2 + 1;
  constexpr int NT = NE * NA * NB;
  constexpr int NG = (KIN | DER) ? NA * NB : 1;
  constexpr int nca = (LA + 1) * (LA + 2) / 2, ncb = (LB + 1) * (LB + 2) / 2;
  constexpr int ncomp = KIND == kMultipole ? (ORD + 1) * (ORD + 2) / 2 : DER ? 3 : 1;
  constexpr std::size_t nel = static_cast<std::size_t>(ncomp * nca * ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    vd S[3][NT];
    vd Tk[3][NG];
    vd a1 = simd::set1(0.0), b2 = a1;
    if constexpr (KIN) {
      a1 = simd::load(R + fA * x.stride);
      b2 = simd::set1(2.0) * simd::load(R + fB * x.stride);
    }
    if constexpr (DER) a1 = simd::set1(2.0) * simd::load(R + fA * x.stride);
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      vd tt[NT] = {};
      vd tk[NG] = {};
      for (int n = 0; n < N; ++n) {
        const vd u = sig * simd::set1(r[n]);
        const vd xa = xpa + u, xb = xpb + u;
        vd qa[MA], qb[MB], qo[NE];
        qa[0] = d == 0 ? simd::set1(wq[n]) * scale : simd::set1(wq[n]);
        for (int i = 1; i < MA; ++i) qa[i] = qa[i - 1] * xa;
        qb[0] = simd::set1(1.0);
        for (int j = 1; j < MB; ++j) qb[j] = qb[j - 1] * xb;
        qo[0] = simd::set1(1.0);
        if constexpr (NE > 1) {
          const vd xo = simd::load(R + (fPO + d) * x.stride) + u;
          for (int e = 1; e < NE; ++e) qo[e] = qo[e - 1] * xo;
        }
        for (int e = 0; e < NE; ++e)
          for (int i = 0; i < NA; ++i) {
            const vd oa = qo[e] * qa[i];
            for (int j = 0; j < NB; ++j) tt[(e * NA + i) * NB + j] = tt[(e * NA + i) * NB + j] + oa * qb[j];
          }
        if constexpr (KIN) {
          // 1/2 g_i^A g_j^B with g_i = i x^(i-1) - 2a x^(i+1) (weights inside qa)
          vd ga[NA], gb[NB];
          for (int i = 0; i < NA; ++i) {
            ga[i] = -(a1 * qa[i + 1]);
            if (i > 0) ga[i] = simd::set1(0.5 * i) * qa[i - 1] + ga[i];
          }
          for (int j = 0; j < NB; ++j) {
            gb[j] = -(b2 * qb[j + 1]);
            if (j > 0) gb[j] = simd::set1(1.0 * j) * qb[j - 1] + gb[j];
          }
          for (int i = 0; i < NA; ++i)
            for (int j = 0; j < NB; ++j) tk[i * NB + j] = tk[i * NB + j] + ga[i] * gb[j];
        }
        if constexpr (DER) {
          // d/dA_x of x_A^i e^{-a x_A^2}: g_i = 2a x^(i+1) - i x^(i-1) (weights inside qa)
          for (int i = 0; i < NA; ++i) {
            vd g = a1 * qa[i + 1];
            if (i > 0) g = g - simd::set1(1.0 * i) * qa[i - 1];
            for (int j = 0; j < NB; ++j) tk[i * NB + j] = tk[i * NB + j] + g * qb[j];
          }
        }
      }
      for (int q = 0; q < NT; ++q) S[d][q] = tt[q];
      if constexpr (KIN | DER)
        for (int q = 0; q < NA * NB; ++q) Tk[d][q] = tk[q];
    }
    if (!x.seg) lane_weights(x, t0);
    std::size_t e = 0;
    for (int c = 0; c < ncomp; ++c) {
      const int ex = KIND == kMultipole ? x.pm->i[c] : 0;
      const int ey = KIND == kMultipole ? x.pm->j[c] : 0;
      const int ez = KIND == kMultipole ? x.pm->k[c] : 0;
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++e) {
          const int ia = x.pa->i[ca], ja = x.pa->j[ca], ka = x.pa->k[ca];
          const int ib = x.pb->i[cb], jb = x.pb->j[cb], kb = x.pb->k[cb];
          const vd sx = S[0][(ex * NA + ia) * NB + ib];
          const vd sy = S[1][(ey * NA + ja) * NB + jb];
          const vd sz_ = S[2][(ez * NA + ka) * NB + kb];
          vd v;
          if constexpr (KIND == kKinetic) {
            const vd tx = Tk[0][ia * (LB + 1) + ib], ty = Tk[1][ja * (LB + 1) + jb], tz = Tk[2][ka * (LB + 1) + kb];
            v = tx * sy * sz_ + sx * ty * sz_ + sx * sy * tz;
          } else if constexpr (DER) {
            if (c == 0)
              v = Tk[0][ia * (LB + 1) + ib] * sy * sz_;
            else if (c == 1)
              v = sx * Tk[1][ja * (LB + 1) + jb] * sz_;
            else
              v = sx * sy * Tk[2][ka * (LB + 1) + kb];
          } else {
            v = sx * sy * sz_;
          }
          accumulate(x, e, nel, v);
        }
    }
  }
}

using Pass2Fn = void (*)(const Ctx&) noexcept;
// [kind/order slot][la][lb], la, lb <= 3; slots: 0 overlap, 1 kinetic, 2 dipole, 3 second moment,
// 4 overlap derivative
constexpr int slot_kind(int s) { return s == 0 ? kOverlap : s == 1 ? kKinetic : s == 4 ? kOverlapDeriv : kMultipole; }
template <int... I>
constexpr std::array<Pass2Fn, sizeof...(I)> pass2_table(std::integer_sequence<int, I...>) {
  return {&pass2_fixed<(I / 4) % 4, I % 4, slot_kind(I / 16), (I / 16 == 2 || I / 16 == 3 ? I / 16 - 1 : 0)>...};
}
constexpr std::array<Pass2Fn, 80> kPass2 = pass2_table(std::make_integer_sequence<int, 80>{});

// ---- pass 2, runtime sizes (any l <= 10, multipole order <= 4) ------------------------------------
void pass2_generic(const Ctx& x, int kind, Workspace& ws) {
  const int la = x.la, lb = x.lb;
  const int KIN = kind == kKinetic ? 1 : 0;
  const int DER = kind == kOverlapDeriv ? 1 : 0;
  const int NA = la + 1, NB = lb + 1, NE = kind == kMultipole ? x.order + 1 : 1;
  const int MA = NA + (KIN | DER), MB = NB + KIN;
  const int N = (la + lb + 2 * KIN + DER + NE - 1) / 2 + 1;
  const int NT = NE * NA * NB, NK = NA * NB;
  const int nca = ncart(la), ncb = ncart(lb);
  const int ncomp = kind == kMultipole ? multipole_ncomp(x.order) : DER ? 3 : 1;
  const std::size_t nel = sz(ncomp) * sz(nca) * sz(ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  Workspace::Scope scope(ws);
  double* S = ws.alloc(sz(3 * NT) * W);
  double* Tk = ws.alloc(sz(3 * NK) * W);
  double* q = ws.alloc(sz(MA + MB + NE + NA + NB) * W);
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    const vd a1 = KIN   ? simd::load(R + fA * x.stride)
                  : DER ? simd::set1(2.0) * simd::load(R + fA * x.stride)
                        : simd::set1(0.0);
    const vd b2 = KIN ? simd::set1(2.0) * simd::load(R + fB * x.stride) : simd::set1(0.0);
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      const vd xpo = NE > 1 ? simd::load(R + (fPO + d) * x.stride) : simd::set1(0.0);  // (PO rows: multipoles only)
      double* Sd = S + sz(d * NT) * W;
      double* Td = Tk + sz(d * NK) * W;
      std::memset(Sd, 0, sz(NT) * W * sizeof(double));
      if (KIN || DER) std::memset(Td, 0, sz(NK) * W * sizeof(double));
      double* qa = q;
      double* qb = qa + sz(MA) * W;
      double* qo = qb + sz(MB) * W;
      double* ga = qo + sz(NE) * W;
      double* gb = ga + sz(NA) * W;
      for (int n = 0; n < N; ++n) {
        const vd u = sig * simd::set1(r[n]);
        const vd xa = xpa + u, xb = xpb + u, xo = xpo + u;
        vd v = d == 0 ? simd::set1(wq[n]) * scale : simd::set1(wq[n]);
        simd::store(qa, v);
        for (int i = 1; i < MA; ++i) simd::store(qa + sz(i) * W, v = v * xa);
        v = simd::set1(1.0);
        simd::store(qb, v);
        for (int j = 1; j < MB; ++j) simd::store(qb + sz(j) * W, v = v * xb);
        v = simd::set1(1.0);
        simd::store(qo, v);
        for (int e = 1; e < NE; ++e) simd::store(qo + sz(e) * W, v = v * xo);
        for (int e = 0; e < NE; ++e)
          for (int i = 0; i < NA; ++i) {
            const vd oa = simd::load(qo + sz(e) * W) * simd::load(qa + sz(i) * W);
            double* srow = Sd + sz((e * NA + i) * NB) * W;
            for (int j = 0; j < NB; ++j)
              simd::store(srow + sz(j) * W, simd::load(srow + sz(j) * W) + oa * simd::load(qb + sz(j) * W));
          }
        if (KIN) {
          // 1/2 g_i^A g_j^B with g_i = i x^(i-1) - 2a x^(i+1) (weights inside qa)
          for (int i = 0; i < NA; ++i) {
            vd g = -(a1 * simd::load(qa + sz(i + 1) * W));
            if (i > 0) g = simd::set1(0.5 * i) * simd::load(qa + sz(i - 1) * W) + g;
            simd::store(ga + sz(i) * W, g);
          }
          for (int j = 0; j < NB; ++j) {
            vd g = -(b2 * simd::load(qb + sz(j + 1) * W));
            if (j > 0) g = simd::set1(1.0 * j) * simd::load(qb + sz(j - 1) * W) + g;
            simd::store(gb + sz(j) * W, g);
          }
          for (int i = 0; i < NA; ++i) {
            const vd gi = simd::load(ga + sz(i) * W);
            double* trow = Td + sz(i * NB) * W;
            for (int j = 0; j < NB; ++j)
              simd::store(trow + sz(j) * W, simd::load(trow + sz(j) * W) + gi * simd::load(gb + sz(j) * W));
          }
        }
        if (DER) {
          // d/dA_x: g_i = 2a x^(i+1) - i x^(i-1) (weights inside qa)
          for (int i = 0; i < NA; ++i) {
            vd g = a1 * simd::load(qa + sz(i + 1) * W);
            if (i > 0) g = g - simd::set1(1.0 * i) * simd::load(qa + sz(i - 1) * W);
            double* trow = Td + sz(i * NB) * W;
            for (int j = 0; j < NB; ++j)
              simd::store(trow + sz(j) * W, simd::load(trow + sz(j) * W) + g * simd::load(qb + sz(j) * W));
          }
        }
      }
    }    if (!x.seg) lane_weights(x, t0);
    std::size_t e = 0;
    for (int c = 0; c < ncomp; ++c) {
      const int ex = kind == kMultipole ? x.pm->i[c] : 0;
      const int ey = kind == kMultipole ? x.pm->j[c] : 0;
      const int ez = kind == kMultipole ? x.pm->k[c] : 0;
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++e) {
          const int ia = x.pa->i[ca], ja = x.pa->j[ca], ka = x.pa->k[ca];
          const int ib = x.pb->i[cb], jb = x.pb->j[cb], kb = x.pb->k[cb];
          const vd sx = simd::load(S + sz((ex * NA + ia) * NB + ib) * W);
          const vd sy = simd::load(S + sz(NT + (ey * NA + ja) * NB + jb) * W);
          const vd sz_ = simd::load(S + sz(2 * NT + (ez * NA + ka) * NB + kb) * W);
          vd v;
          if (kind == kKinetic) {
            const vd tx = simd::load(Tk + sz(ia * NB + ib) * W);
            const vd ty = simd::load(Tk + sz(NK + ja * NB + jb) * W);
            const vd tz = simd::load(Tk + sz(2 * NK + ka * NB + kb) * W);
            v = tx * sy * sz_ + sx * ty * sz_ + sx * sy * tz;
          } else if (DER) {
            if (c == 0)
              v = simd::load(Tk + sz(ia * NB + ib) * W) * sy * sz_;
            else if (c == 1)
              v = sx * simd::load(Tk + sz(NK + ja * NB + jb) * W) * sz_;
            else
              v = sx * sy * simd::load(Tk + sz(2 * NK + ka * NB + kb) * W);
          } else {
            v = sx * sy * sz_;
          }
          accumulate(x, e, nel, v);
        }
    }
  }
}

// ---- pass 2, second derivatives d2/dA_u dA_v (kinds kOverlapHess, kKineticHess), runtime sizes -----------
// f_k = d^k/dx^k of x_A^i e^{-a x_A^2}, g_k likewise for (j, b). On f a centre derivative is d/dA = -d/dx,
// and every 1-D integral depends on A - B only (d/dA = -d/dB), which gives the balanced forms
//   S0 = int f0 g0,   S1 = dS0/dA = -int f1 g0,   S2 = d2S0/dA2 = -int f1 g1,
//   T0 = 1/2 int f1 g1 = -S2/2,   T1 = dT0/dA = -1/2 int f2 g1,   T2 = d2T0/dA2 = -1/2 int f2 g2
// (never int f2 g0 or int f3 g1, whose terms cancel like the ket-only kinetic form above), with
//   f1_i = i x^(i-1) - 2a x^(i+1),   f2_i = i(i-1) x^(i-2) - 2a(2i+1) x^i + 4a^2 x^(i+2).
// Components (u, v; w the third direction), out[6] in the order xx, xy, xz, yy, yz, zz:
//   overlap  uu: S2_u S0_v S0_w                                   uv: S1_u S1_v S0_w
//   kinetic  uu: T2_u S0_v S0_w + S2_u (T0_v S0_w + S0_v T0_w)    uv: (T1_u S1_v + S1_u T1_v) S0_w + S1_u S1_v T0_w
// Integrand degree la + lb + 2 (overlap) / la + lb + 4 (kinetic): exact with N = degree/2 + 1 nodes.
template <bool KIN>
void pass2_hess(const Ctx& x, Workspace& ws) {
  const int la = x.la, lb = x.lb;
  const int NA = la + 1, NB = lb + 1, NK = NA * NB;
  const int MA = NA + (KIN ? 2 : 1), MB = NB + (KIN ? 2 : 1);
  const int N = (la + lb + (KIN ? 4 : 2)) / 2 + 1;
  constexpr int ntab = KIN ? 5 : 3;  // S0, S1, S2 [, T1, T2]
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t nel = 6 * sz(nca) * sz(ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  static constexpr int cu[6] = {0, 0, 0, 1, 1, 2}, cv[6] = {0, 1, 2, 1, 2, 2};
  Workspace::Scope scope(ws);
  double* tab = ws.alloc(sz(3 * ntab * NK) * W);  // [d][table][i][j][lane]
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    const vd a2 = simd::set1(2.0) * simd::load(R + fA * x.stride);
    const vd b2 = simd::set1(2.0) * simd::load(R + fB * x.stride);
    [[maybe_unused]] const vd a4 = a2 * a2, b4 = b2 * b2;
    std::memset(tab, 0, sz(3 * ntab * NK) * W * sizeof(double));
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      double* Td = tab + sz(d * ntab * NK) * W;
      for (int n = 0; n < N; ++n) {
        const vd u = sig * simd::set1(r[n]);
        const vd xa = xpa + u, xb = xpb + u;
        vd qa[kMaxL + 3], qb[kMaxL + 3];
        qa[0] = d == 0 ? simd::set1(wq[n]) * scale : simd::set1(wq[n]);
        for (int i = 1; i < MA; ++i) qa[i] = qa[i - 1] * xa;
        qb[0] = simd::set1(1.0);
        for (int j = 1; j < MB; ++j) qb[j] = qb[j - 1] * xb;
        vd m1[kMaxL + 1], g1[kMaxL + 1];
        [[maybe_unused]] vd h2[kMaxL + 1], g2[kMaxL + 1];
        for (int i = 0; i < NA; ++i) {
          vd t = a2 * qa[i + 1];  // -f1
          if (i > 0) t = t - simd::set1(1.0 * i) * qa[i - 1];
          m1[i] = t;
          if constexpr (KIN) {  // -f2 / 2
            vd h = simd::set1(0.5 * (2 * i + 1)) * a2 * qa[i] - simd::set1(0.5) * a4 * qa[i + 2];
            if (i > 1) h = h - simd::set1(0.5 * i * (i - 1)) * qa[i - 2];
            h2[i] = h;
          }
        }
        for (int j = 0; j < NB; ++j) {
          vd t = -(b2 * qb[j + 1]);  // g1
          if (j > 0) t = simd::set1(1.0 * j) * qb[j - 1] + t;
          g1[j] = t;
          if constexpr (KIN) {  // g2
            vd h = b4 * qb[j + 2] - simd::set1(1.0 * (2 * j + 1)) * b2 * qb[j];
            if (j > 1) h = h + simd::set1(1.0 * j * (j - 1)) * qb[j - 2];
            g2[j] = h;
          }
        }
        for (int i = 0; i < NA; ++i) {
          const vd f0 = qa[i], mi = m1[i];
          double* s0 = Td + sz(i * NB) * W;
          double* s1 = s0 + sz(NK) * W;
          double* s2 = s1 + sz(NK) * W;
          for (int j = 0; j < NB; ++j) {
            const std::size_t o = sz(j) * W;
            simd::store(s0 + o, simd::load(s0 + o) + f0 * qb[j]);
            simd::store(s1 + o, simd::load(s1 + o) + mi * qb[j]);
            simd::store(s2 + o, simd::load(s2 + o) + mi * g1[j]);
          }
          if constexpr (KIN) {
            const vd hi = h2[i];
            double* t1 = s2 + sz(NK) * W;
            double* t2 = t1 + sz(NK) * W;
            for (int j = 0; j < NB; ++j) {
              const std::size_t o = sz(j) * W;
              simd::store(t1 + o, simd::load(t1 + o) + hi * g1[j]);
              simd::store(t2 + o, simd::load(t2 + o) + hi * g2[j]);
            }
          }
        }
      }
    }
    if (!x.seg) lane_weights(x, t0);
    for (int ca = 0; ca < nca; ++ca)
      for (int cb = 0; cb < ncb; ++cb) {
        const int pa[3] = {x.pa->i[ca], x.pa->j[ca], x.pa->k[ca]};
        const int pb[3] = {x.pb->i[cb], x.pb->j[cb], x.pb->k[cb]};
        vd s0[3], s1[3], s2[3];
        [[maybe_unused]] vd k0[3], k1[3], k2[3];
        for (int d = 0; d < 3; ++d) {
          const double* Td = tab + sz(d * ntab * NK + pa[d] * NB + pb[d]) * W;
          s0[d] = simd::load(Td);
          s1[d] = simd::load(Td + sz(NK) * W);
          s2[d] = simd::load(Td + sz(2 * NK) * W);
          if constexpr (KIN) {
            k0[d] = simd::set1(-0.5) * s2[d];
            k1[d] = simd::load(Td + sz(3 * NK) * W);
            k2[d] = simd::load(Td + sz(4 * NK) * W);
          }
        }
        for (int c = 0; c < 6; ++c) {
          const int u = cu[c], v = cv[c];
          vd val;
          if (u == v) {
            const int w1 = (u + 1) % 3, w2 = (u + 2) % 3;
            if constexpr (KIN)
              val = k2[u] * s0[w1] * s0[w2] + s2[u] * (k0[w1] * s0[w2] + s0[w1] * k0[w2]);
            else
              val = s2[u] * s0[w1] * s0[w2];
          } else {
            const int w = 3 - u - v;
            if constexpr (KIN)
              val = (k1[u] * s1[v] + s1[u] * k1[v]) * s0[w] + s1[u] * s1[v] * k0[w];
            else
              val = s1[u] * s1[v] * s0[w];
          }
          accumulate(x, (sz(c) * sz(nca) + sz(ca)) * sz(ncb) + sz(cb), nel, val);
        }
      }
  }
}

}  // namespace

void one_body_gh(int kind, const ShellView& a, const ShellView& b, const double* origin, int order, Angular ang,
                 Workspace& ws, double* out) {
  check_l(a);
  check_l(b);
  if (kind != kMultipole) order = 0;
  const int la = a.l, lb = b.l;
  const int Ka = a.ncontr, Kb = b.ncontr, Kab = Ka * Kb;
  const bool seg = Kab == 1;
  const bool sph = ang == Angular::Spherical;
  const int nca = ncart(la), ncb = ncart(lb);
  const bool hess = kind == kOverlapHess || kind == kKineticHess;
  const int ncomp = kind == kMultipole ? multipole_ncomp(order) : kind == kOverlapDeriv ? 3 : hess ? 6 : 1;
  // spherical folding of l <= 1 indices (not for multipoles: see header)
  const bool fold_ok = sph && kind != kMultipole;
  const gh::CartPowers* pa = (fold_ok && la == 1) ? &kP1Sph : &gh::cart_powers(la);
  const gh::CartPowers* pb = (fold_ok && lb == 1) ? &kP1Sph : &gh::cart_powers(lb);
  double fold = 1.0;
  if (fold_ok) {
    if (la <= 1) fold *= la == 0 ? kF0 : kF1;
    if (lb <= 1) fold *= lb == 0 ? kF0 : kF1;
  }
  const bool tra = sph && (kind == kMultipole || la >= 2);
  const bool trb = sph && (kind == kMultipole || lb >= 2);
  const std::size_t nel = sz(ncomp) * sz(nca) * sz(ncb);

  Workspace::Scope scope(ws);
  const int npair = a.nprim * b.nprim;
  const int stride = (npair + W - 1) / W * W;
  double* R = ws.alloc(sz(kFields) * sz(stride > 0 ? stride : W) + sz(stride) * sz(Kab) + sz(Kab) * W +
                       nel * sz(Kab) * W);
  double* wpair = R + sz(kFields) * sz(stride > 0 ? stride : W);
  double* wv = wpair + sz(stride) * sz(Kab);
  double* accv = wv + sz(Kab) * W;
  std::memset(accv, 0, nel * sz(Kab) * W * sizeof(double));

  // ---- pass 1: primitive pairs t = ia * nb + ib (SIMD over t) ---------------------------------
  const double AB[3] = {a.center[0] - b.center[0], a.center[1] - b.center[1], a.center[2] - b.center[2]};
  const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  double AO[3] = {0.0, 0.0, 0.0};
  if (kind == kMultipole)
    for (int d = 0; d < 3; ++d) AO[d] = a.center[d] - origin[d];
  double* ea_t = R + fA * sz(stride);  // exponents (kept for the kinetic gradients)
  double* eb_t = R + fB * sz(stride);
  double* w_t = R + fScale * sz(stride);
  for (int t = 0; t < stride; ++t) {
    if (t < npair) {
      const int ia = t / b.nprim, ib = t % b.nprim;
      ea_t[t] = a.exps[ia];
      eb_t[t] = b.exps[ib];
      if (seg) {
        w_t[t] = a.coefs[ia] * b.coefs[ib] * fold;
      } else {
        w_t[t] = fold;
        for (int ka = 0; ka < Ka; ++ka)
          for (int kb = 0; kb < Kb; ++kb)
            wpair[sz(t) * sz(Kab) + sz(ka * Kb + kb)] = a.coefs[ka * a.nprim + ia] * b.coefs[kb * b.nprim + ib];
      }
    } else {  // padding lanes: weight 0, harmless exponents
      ea_t[t] = 1.0;
      eb_t[t] = 1.0;
      w_t[t] = 0.0;
      for (int k = 0; k < Kab; ++k) wpair[sz(t) * sz(Kab) + sz(k)] = 0.0;
    }
  }
  const double pi15 = kPi * std::sqrt(kPi);
  for (int t = 0; t < stride; t += W) {
    const vd ea = simd::load(ea_t + t), eb = simd::load(eb_t + t);
    const vd p = ea + eb;
    const vd is = simd::set1(1.0) / p;
    const vd sig = simd::sqrt(p) * is;  // p^-1/2
    const vd K = exp_neg(ea * eb * is * simd::set1(AB2));
    simd::store(R + fScale * sz(stride) + sz(t), simd::load(w_t + t) * K * simd::set1(pi15) * (is * sig));
    simd::store(R + fSig * sz(stride) + sz(t), sig);
    for (int d = 0; d < 3; ++d) {
      const vd pa_ = simd::set1(-AB[d]) * eb * is;  // P - A = -(b/p)(A - B)
      simd::store(R + (fPA + d) * sz(stride) + sz(t), pa_);
      simd::store(R + (fPB + d) * sz(stride) + sz(t), simd::set1(AB[d]) * ea * is);
      if (kind == kMultipole) simd::store(R + (fPO + d) * sz(stride) + sz(t), pa_ + simd::set1(AO[d]));
    }
  }

  // ---- pass 2 ------------------------------------------------------------------------------------
  const Ctx x{R, sz(stride), stride / W, la, lb, order, pa, pb, &gh::cart_powers(order), accv, seg, Kab, wpair, wv};
  if (kind == kOverlapHess) {
    pass2_hess<false>(x, ws);
  } else if (kind == kKineticHess) {
    pass2_hess<true>(x, ws);
  } else if (la <= 3 && lb <= 3 && order <= 2) {
    const int slot = kind == kOverlap ? 0 : kind == kKinetic ? 1 : kind == kOverlapDeriv ? 4 : 1 + order;
    kPass2[sz(slot * 16 + la * 4 + lb)](x);
  } else {
    pass2_generic(x, kind, ws);
  }

  // ---- multipoles, spherical, la <= 1: the l <= 1 steps of the cart_to_sph sequence are a factor
  // and a permutation per element; they are fused into the lane reduction with exactly the products
  // the sequence performs (index a: t = c_a * x; index b, lb <= 1: c_b * t), so the result stays
  // bit-identical to cart_to_sph of the cartesian block.
  struct Map1 {
    int f[3];
    double v[3];
    bool ok;
  };
  static const Map1 kMap[2] = {
      {{0, 0, 0}, {kF0, 0.0, 0.0}, true},  // l = 0: math::cart2sph_transform multiplies by sqrt(1/(4 pi))
      [] {
        Map1 m{{0, 0, 0}, {0.0, 0.0, 0.0}, true};
        const math::Cart2SphRow* rows = math::cart2sph_sparse(1);
        for (int s = 0; s < 3; ++s) {
          if (rows[s].count != 1) m.ok = false;
          m.f[rows[s].idx[0]] = s;
          m.v[rows[s].idx[0]] = rows[s].val[0];
        }
        return m;
      }()};
  if (kind == kMultipole && sph && la <= 1 && kMap[1].ok) {
    const Map1& ma = kMap[la];
    const int nsa = nca, nsb = nsph(lb);
    double* t1 = lb <= 1 ? nullptr : ws.alloc(sz(ncomp) * sz(Ka * nsa) * sz(Kb * ncb));
    for (int c = 0; c < ncomp; ++c)
      for (int ka = 0; ka < Ka; ++ka)
        for (int kb = 0; kb < Kb; ++kb) {
          const std::size_t kk = sz(ka * Kb + kb);
          for (int ca = 0; ca < nca; ++ca) {
            const double* s = accv + ((kk * sz(ncomp) + sz(c)) * sz(nca) + sz(ca)) * sz(ncb) * W;
            const std::size_t row = (sz(c) * sz(Ka) + sz(ka)) * sz(nsa) + sz(ma.f[ca]);
            if (lb <= 1) {
              const Map1& mb = kMap[lb];
              double* o = out + row * sz(Kb * nsb) + sz(kb) * sz(nsb);
              for (int cb = 0; cb < ncb; ++cb) {
                const double t = ma.v[ca] * simd::hsum(simd::load(s + sz(cb) * W));
                o[mb.f[cb]] = mb.v[cb] * t;
              }
            } else {
              double* o = t1 + row * sz(Kb * ncb) + sz(kb) * sz(ncb);
              for (int cb = 0; cb < ncb; ++cb) o[cb] = ma.v[ca] * simd::hsum(simd::load(s + sz(cb) * W));
            }
          }
        }
    if (lb >= 2) math::cart2sph_transform(lb, sz(ncomp) * sz(Ka * nsa) * sz(Kb), 1, t1, out);
    return;
  }

  // ---- lane reduction into the contracted block [comp][ka][ca][kb][cb] ------------------------
  double* blk = (tra || trb) ? ws.alloc(nel * sz(Kab)) : out;
  for (int c = 0; c < ncomp; ++c)
    for (int ka = 0; ka < Ka; ++ka)
      for (int kb = 0; kb < Kb; ++kb) {
        const std::size_t kk = sz(ka * Kb + kb);
        for (int ca = 0; ca < nca; ++ca) {
          double* o = blk + ((sz(c) * sz(Ka) + sz(ka)) * sz(nca) + sz(ca)) * sz(Kb * ncb) + sz(kb) * sz(ncb);
          const double* s = accv + ((kk * sz(ncomp) + sz(c)) * sz(nca) + sz(ca)) * sz(ncb) * W;
          for (int cb = 0; cb < ncb; ++cb) o[cb] = simd::hsum(simd::load(s + sz(cb) * W));
        }
      }
  if (!tra && !trb) return;
  // cart -> sph in the order of kernel::cart_to_sph (index a, then index b)
  const int nsa = tra ? nsph(la) : nca;
  if (tra && trb) {
    double* t1 = ws.alloc(sz(ncomp) * sz(Ka * nsa) * sz(Kb * ncb));
    math::cart2sph_transform(la, sz(ncomp) * sz(Ka), sz(Kb * ncb), blk, t1);
    math::cart2sph_transform(lb, sz(ncomp) * sz(Ka * nsa) * sz(Kb), 1, t1, out);
  } else if (tra) {
    math::cart2sph_transform(la, sz(ncomp) * sz(Ka), sz(Kb * ncb), blk, out);
  } else {
    math::cart2sph_transform_last(lb, sz(ncomp) * sz(Ka * nca) * sz(Kb), blk, out);
  }
}

}  // namespace bite::kernel
